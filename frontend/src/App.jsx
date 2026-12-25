import { useState, useRef, useEffect } from "react";
import { askAssistant, resetChatSession } from "./services/api";
import "./App.css";

const SUGGESTIONS = [
  { label: "FD Minimum Deposit", q: "What is the minimum deposit for a fixed deposit?" },
  { label: "UPI Failed Reversal", q: "When will a failed UPI transaction be reversed?" },
  { label: "Credit Card Cashback", q: "What is the cashback on the FinBase Neo credit card?" },
  { label: "Loan Foreclosure", q: "What is the foreclosure charge if I close my personal loan within 18 months?" },
  { label: "Video KYC Docs", q: "What documents are accepted for KYC?" },
  { label: "Out-of-Scope Test", q: "Does FinBase offer a 30-year home loan?" },
];

function SourceCard({ src }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="source-card">
      <button className="source-header" onClick={() => setOpen(!open)}>
        <span className="source-title"><strong>{src.document}</strong> · Page {src.page}</span>
        <span className="source-meta">{Math.round(src.confidence * 100)}% match {open ? "▲" : "▼"}</span>
      </button>
      <div className="source-section">{src.section}</div>
      {open && (
        <div className="source-snippet">
          <p>{src.snippet}</p>
          <span className="source-date">Effective: {src.effective_date}</span>
        </div>
      )}
    </div>
  );
}

export default function App() {
  const [messages, setMessages] = useState([
    {
      role: "assistant",
      text: "Hello! I'm FinBase's grounded AI Support Assistant. Ask me anything about Fixed Deposits, UPI, Credit Cards, Savings, Personal Loans, or KYC.",
      sources: [],
      grounded: true,
      confidence_level: null,
    },
  ]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [convId, setConvId] = useState(() => `session_${Date.now()}`);
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  async function sendQuestion(text) {
    const q = text.trim();
    if (!q || loading) return;
    setError("");
    setInput("");
    setMessages((prev) => [...prev, { role: "user", text: q }]);
    setLoading(true);
    try {
      const data = await askAssistant(q, convId);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: data.answer,
          sources: data.sources || [],
          grounded: data.grounded,
          confidence_level: data.confidence_level,
        },
      ]);
    } catch (err) {
      setError(err.message || "Could not reach backend API.");
    } finally {
      setLoading(false);
    }
  }

  async function handleReset() {
    await resetChatSession(convId).catch(() => {});
    setConvId(`session_${Date.now()}`);
    setError("");
    setMessages([
      {
        role: "assistant",
        text: "Conversation reset. How can I help you with FinBase products today?",
        sources: [],
        grounded: true,
        confidence_level: null,
      },
    ]);
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <h1>FinBase Support</h1>
          <span className="subtitle">Hybrid RAG · Verified Citations · Zero Hallucination</span>
        </div>
        <button className="reset-btn" onClick={handleReset}>New Chat</button>
      </header>
      <div className="suggestions">
        {SUGGESTIONS.map((s) => (
          <button key={s.label} className="pill" onClick={() => sendQuestion(s.q)}>{s.label}</button>
        ))}
      </div>
      <main className="chat-window">
        {messages.map((m, idx) => (
          <div key={idx} className={`msg-row ${m.role}`}>
            <div className={`bubble ${m.role}`}>
              {m.role === "assistant" && m.confidence_level && (
                <span className={`badge ${!m.grounded ? "badge-none" : m.confidence_level === "High" ? "badge-high" : "badge-med"}`}>
                  {m.grounded ? `${m.confidence_level} Confidence` : "Not in Knowledge Base"}
                </span>
              )}
              <p className="msg-text">{m.text}</p>
              {m.sources && m.sources.length > 0 && (
                <div className="sources-wrap">
                  <div className="sources-label">Verified Sources ({m.sources.length})</div>
                  {m.sources.map((src, sIdx) => <SourceCard key={sIdx} src={src} />)}
                </div>
              )}
            </div>
          </div>
        ))}
        {loading && <div className="msg-row assistant"><div className="bubble assistant typing">Searching FinBase policy docs...</div></div>}
        {error && <div className="error-banner">{error}</div>}
        <div ref={endRef} />
      </main>
      <form className="input-bar" onSubmit={(e) => { e.preventDefault(); sendQuestion(input); }}>
        <input type="text" value={input} onChange={(e) => setInput(e.target.value)} placeholder="Ask about FD rates, UPI limits, credit cards, loans, or KYC..." disabled={loading} />
        <button type="submit" disabled={loading || !input.trim()}>Send</button>
      </form>
    </div>
  );
}
