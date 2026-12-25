const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

export async function askAssistant(question, conversationId) {
  const res = await fetch(`${API_BASE}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, conversation_id: conversationId }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Server error (${res.status})`);
  }
  return res.json();
}

export async function resetChatSession(conversationId) {
  await fetch(`${API_BASE}/api/chat/${conversationId}`, { method: "DELETE" });
}
