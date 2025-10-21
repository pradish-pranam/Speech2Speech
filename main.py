import dash
from dash import dcc, html, Input, Output, State, ctx
import dash_bootstrap_components as dbc
import sounddevice as sd
import soundfile as sf
from faster_whisper import WhisperModel
from groq import Groq

import wave
from piper.voice import PiperVoice

import time
import threading
import queue

from dotenv import load_dotenv
import os

# Configuration
MODEL_PATH = "en_US-lessac-medium.onnx"
DURATION = 5
FS = 16000


api_key = os.getenv("GROQ_API_KEY")

# Initialize models
client = Groq(api_key)
whisper_model = WhisperModel("tiny", device="cpu")




# Global state
conversation_state = {
    'active': False,
    'should_stop': False,
    'audio_playing': False,
    'status': 'Ready',
    'user_text': '',
    'ai_response': ''
}

audio_thread = None
message_queue = queue.Queue()

def record_and_transcribe():
    """Record audio and transcribe it"""
    try:
        message_queue.put({'type': 'status', 'message': 'Listening...'})
        
        # Record audio
        audio = sd.rec(int(DURATION * FS), samplerate=FS, channels=1, dtype='float32')
        sd.wait()
        
        # Save to temporary file
        sf.write("temp_audio.wav", audio, FS)
        
        # Transcribe
        segments, info = whisper_model.transcribe("temp_audio.wav")
        text = " ".join([segment.text for segment in segments])
        
        return text.strip()
        
    except Exception as e:
        print(f"Error in record_and_transcribe: {e}")
        return ""

def generate_response(user_text):
    """Generate response using Groq"""
    try:
        chat_completion = client.chat.completions.create(
        messages=[{"role": "user", "content": user_text}],
        model="llama-3.3-70b-versatile"
    )
        reply = chat_completion.choices[0].message.content
        return reply
    except Exception as e:
        print(f"Error in generate_response: {e}")
        return "I'm sorry, I encountered an error processing your request."

def speak_piper(text, model_path):
    """Text to speech using Piper with sounddevice playback"""
    if conversation_state['should_stop']:
        return
    
    try:
        message_queue.put({'type': 'status', 'message': 'Generating speech...'})
        
        # Generate speech with Piper
        voice = PiperVoice.load(model_path)
        wav_path = "response.wav"
        
        with wave.open(wav_path, "wb") as wav_file:
            voice.synthesize_wav(text, wav_file)
        
        if conversation_state['should_stop']:
            return
        
        message_queue.put({'type': 'status', 'message': 'Speaking...'})
        conversation_state['audio_playing'] = True
        
        # Play audio using sounddevice
        data, samplerate = sf.read(wav_path)
        sd.play(data, samplerate)
        sd.wait()
        
        conversation_state['audio_playing'] = False
        
    except Exception as e:
        print(f"Error in speak_piper: {e}")
        conversation_state['should_stop'] = True
    finally:
        # Cleanup
        if os.path.exists("response.wav"):
            try:
                time.sleep(0.1)
                os.remove("response.wav")
            except:
                pass

def conversation_loop():
    """Main conversation loop running in separate thread"""
    conversation_state['active'] = True
    conversation_state['should_stop'] = False
    
    # Initial greeting
    message_queue.put({'type': 'status', 'message': 'AI is greeting you...'})
    greeting = "Hello! I'm Jaris AI ,voice assistant. I'm currently under development , so please ask me general questions.How can I help you today?"
    message_queue.put({'type': 'ai_response', 'message': greeting})
    speak_piper(greeting, MODEL_PATH)
    
    if conversation_state['should_stop']:
        conversation_state['active'] = False
        return
    
    # Start conversation loop
    while conversation_state['active'] and not conversation_state['should_stop']:
        # Record user input
        user_text = record_and_transcribe()
        
        if conversation_state['should_stop']:
            break
        
        if user_text.strip():
            message_queue.put({'type': 'user_text', 'message': user_text})
            message_queue.put({'type': 'status', 'message': 'Thinking...'})
            
            # Generate response
            response = generate_response(user_text)
            message_queue.put({'type': 'ai_response', 'message': response})
            
            if conversation_state['should_stop']:
                break
            
            # Speak response
            speak_piper(response, MODEL_PATH)
            
            if conversation_state['should_stop']:
                break
        else:
            message_queue.put({'type': 'status', 'message': ' No speech detected. Listening again...'})
            time.sleep(1)
    
    conversation_state['active'] = False
    message_queue.put({'type': 'status', 'message': ' Ready to start'})

# Initialize Dash app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

app.layout = dbc.Container([
    dbc.Row([
        dbc.Col([
            html.H1("Jarvis AI", className="text-center mb-4 mt-4"),
        ])
    ]),
    
    dbc.Row([
        dbc.Col([
            dbc.ButtonGroup([
                dbc.Button("Start Conversation", id="start-btn", color="success", className="me-2"),
                dbc.Button("Stop Speaking", id="stop-btn", color="warning", className="me-2"),
                dbc.Button("End Conversation", id="end-btn", color="danger"),
            ], className="mb-3")
        ])
    ]),
    
    dbc.Row([
        dbc.Col([
            dbc.Alert(id="status-display", color="info", className="mb-3"),
        ])
    ]),
    
    dbc.Row([
        dbc.Col([
            html.Div([
                html.H4("Conversation"),
                html.Hr(),
                html.Div(id="conversation-display", style={
                    'height': '400px',
                    'overflowY': 'auto',
                    'border': '1px solid #ddd',
                    'padding': '15px',
                    'borderRadius': '5px',
                    'backgroundColor': '#f8f9fa'
                })
            ])
        ])
    ]),
    
    # Interval component for updating UI
    dcc.Interval(id='interval-component', interval=500, n_intervals=0),
    
    # Store for conversation history
    dcc.Store(id='conversation-store', data=[])
], fluid=True, className="py-3")

@app.callback(
    Output('conversation-store', 'data'),
    Output('status-display', 'children'),
    Output('status-display', 'color'),
    Output('start-btn', 'disabled'),
    Output('stop-btn', 'disabled'),
    Output('end-btn', 'disabled'),
    Input('start-btn', 'n_clicks'),
    Input('stop-btn', 'n_clicks'),
    Input('end-btn', 'n_clicks'),
    Input('interval-component', 'n_intervals'),
    State('conversation-store', 'data'),
    prevent_initial_call=True
)
def handle_buttons(start_clicks, stop_clicks, end_clicks, n_intervals, conversation_history):
    global audio_thread
    
    triggered_id = ctx.triggered_id
    
    # Handle button clicks
    if triggered_id == 'start-btn':
        if not conversation_state['active']:
            conversation_state['should_stop'] = False
            audio_thread = threading.Thread(target=conversation_loop, daemon=True)
            audio_thread.start()
            conversation_history = []
    
    elif triggered_id == 'stop-btn':
        conversation_state['should_stop'] = True
        sd.stop()
        time.sleep(0.2)
        conversation_state['should_stop'] = False
    
    elif triggered_id == 'end-btn':
        conversation_state['should_stop'] = True
        conversation_state['active'] = False
        sd.stop()
    
    # Process messages from queue
    while not message_queue.empty():
        msg = message_queue.get()
        if msg['type'] == 'status':
            conversation_state['status'] = msg['message']
        elif msg['type'] == 'user_text':
            conversation_history.append({'role': 'user', 'text': msg['message']})
        elif msg['type'] == 'ai_response':
            conversation_history.append({'role': 'ai', 'text': msg['message']})
    
    # Determine status color
    status_text = conversation_state['status']
    if 'Ready' in status_text:
        color = 'success'
    elif 'Error' in status_text:
        color = 'danger'
    elif 'Speaking' in status_text or 'Listening' in status_text:
        color = 'primary'
    else:
        color = 'info'
    
    # Button states
    start_disabled = conversation_state['active']
    stop_disabled = not conversation_state['active']
    end_disabled = not conversation_state['active']
    
    return conversation_history, status_text, color, start_disabled, stop_disabled, end_disabled

@app.callback(
    Output('conversation-display', 'children'),
    Input('conversation-store', 'data')
)
def update_conversation_display(conversation_history):
    if not conversation_history:
        return html.P("No conversation yet. Click 'Start Conversation' to begin.", 
                     className="text-muted")
    
    elements = []
    for msg in conversation_history:
        if msg['role'] == 'user':
            elements.append(
                dbc.Alert([
                    html.Strong("You: "),
                    html.Span(msg['text'])
                ], color="light", className="mb-2")
            )
        else:
            elements.append(
                dbc.Alert([
                    html.Strong("AI: "),
                    html.Span(msg['text'])
                ], color="primary", className="mb-2")
            )
    
    return elements

if __name__ == '__main__':
    app.run(debug=True, port=8050)

