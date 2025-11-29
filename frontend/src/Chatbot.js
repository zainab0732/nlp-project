// src/Chatbot.js
import { useState } from "react";
import axios from "axios";
import './Chatbot.css';
import ReactMarkdown from "react-markdown";

function Chatbot() {
    const [messages, setMessages] = useState([]);
    const [input, setInput] = useState("");
    const [listening, setListening] = useState(false);
    const [isTyping, setIsTyping] = useState(false);

    const speak = (text) => {
        if (!window.speechSynthesis) return;
        const utterance = new SpeechSynthesisUtterance(text);
        utterance.lang = "en-US";
        utterance.pitch = 1.2;
        utterance.rate = 1.4;
        utterance.volume = 1;
        window.speechSynthesis.speak(utterance);
    };

    const sendMessage = async (text, shouldSpeak = false) => {
        if (!text.trim()) return;

        const userMessage = { sender: "user", text: text };
        setMessages((prev) => [...prev, userMessage]);
        setInput("");
        setIsTyping(true);

        try {
            const res = await axios.post("http://127.0.0.1:8000/api/ask/", {
                question: text
            });

            setTimeout(() => {
                const botReply = res.data.answer;
                setMessages((prev) => [...prev, { sender: "bot", text: botReply }]);
                setIsTyping(false);
                if (shouldSpeak) speak(botReply);
            }, 500);

        } catch (error) {
            console.error("Error:", error);
            setTimeout(() => {
                setMessages((prev) => [...prev, {
                    sender: "bot",
                    text: "Oops! Something went wrong. Please try again! 🥺"
                }]);
                setIsTyping(false);
            }, 500);
        }
    };

    const handleVoice = () => {
        const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (!SpeechRecognition) {
            alert("Your browser doesn't support speech recognition 😢");
            return;
        }

        const recognition = new SpeechRecognition();
        recognition.continuous = false;
        recognition.lang = "en-US";

        setListening(true);
        recognition.start();

        recognition.onresult = (event) => {
            const transcript = event.results[0][0].transcript;
            setInput(transcript);
            sendMessage(transcript, true);
        };

        recognition.onend = () => setListening(false);
        recognition.onerror = () => setListening(false);
    };

    return (
        <div className="chatbot-container">
            <div className="chatbot-card">

                {/* Galaxy Header */}
                <div className="chatbot-header">
                    <h1>
                        <span className="emoji-sparkle">✨</span>
                        <p className="subtitle">Your FAST-NUCES Guide </p>
                        <span className="emoji-sparkle">✨</span>
                    </h1>
                </div>

                {/* Messages */}
                <div className="messages-container">
                    {messages.length === 0 && (
                        <div className="welcome-message">
                            <div className="welcome-emoji"></div>
                            <p className="welcome-text">Welcome🌟</p>
                            <p className="welcome-subtext">Ask anything about FAST-NUCES</p>
                        </div>
                    )}

                    {messages.map((m, i) => (
                        <div key={i} className={`message ${m.sender}`}>
                            <div className="message-bubble">
                                {m.sender === "bot" && <div className="bot-emoji">🌠</div>}
                                {m.sender === "bot" ? (
                                    <ReactMarkdown
                                        components={{
                                            p: ({ node, ...props }) => <p {...props} className="message-text" />,
                                            li: ({ node, ...props }) => <li {...props} className="message-text" />,
                                            code: ({ node, ...props }) => <code {...props} className="message-text" />,
                                        }}
                                    >
                                        {m.text}
                                    </ReactMarkdown>

                                ) : (
                                    <span className="message-text">{m.text}</span>
                                )}
                                {m.sender === "bot" && (
                                    <span
                                        className="speaker-icon"
                                        onClick={() => speak(m.text)}
                                        title="Listen"
                                    >
                                        🔊
                                    </span>
                                )}
                            </div>
                        </div>
                    ))}


                    {isTyping && (
                        <div className="message bot">
                            <div className="message-bubble typing">
                                <span className="bot-emoji">🌠</span>
                                <div className="typing-dots">
                                    <span></span>
                                    <span></span>
                                    <span></span>
                                </div>
                            </div>
                        </div>
                    )}
                </div>

                {/* Input */}
                <div className="input-area">
                    <input
                        className="message-input"
                        value={input}
                        onChange={(e) => setInput(e.target.value)}
                        onKeyDown={(e) => {
                            if (e.key === "Enter") sendMessage(input, false);
                        }}
                        placeholder="Type your message"
                    />

                    <button
                        className="send-button"
                        onClick={() => sendMessage(input, false)}
                    >
                        Send
                    </button>

                    <button
                        className={`voice-button ${listening ? 'listening' : ''}`}
                        onClick={handleVoice}
                    >
                        {listening ? "🎙️" : "🎤"}
                        {listening && <span className="recording-dot"></span>}
                    </button>
                </div>
            </div>
        </div>
    );
}

export default Chatbot;
