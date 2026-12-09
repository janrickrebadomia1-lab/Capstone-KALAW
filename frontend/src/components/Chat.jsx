import React, { useState, useRef, useEffect, forwardRef, useImperativeHandle } from "react";
import Kalaw from "../assets/kalaw.jpg";
import "../styles/Chat.css";

const API_URL = (import.meta.env.VITE_API_URL || "").replace(/\/+$/, "");

const SUGGESTIONS = [
  { icon: "🎓", title: "Promotion Guidelines",  desc: "Requirements and process for faculty promotion",    question: "What are the guidelines for promotion?" },
  { icon: "📚", title: "Teaching Load",          desc: "Hours and workload for full-time faculty",          question: "How many hours is a full-time teaching load?" },
  { icon: "🗓️", title: "Leave Benefits",         desc: "Vacation, sick leave, and other policies",         question: "How is leave of absence applied for?" },
  { icon: "📝", title: "Evaluation Criteria",    desc: "Learn how faculty performance is evaluated",       question: "What criteria are used for faculty evaluation?" }
];

// ── Ids ────────────────────────────────────────────────────────────────────────
// crypto.randomUUID() only exists in secure contexts (https / localhost). Falling back
// keeps the app from crashing when it is opened over plain http, e.g. a LAN address.
const newId = () =>
  globalThis.crypto?.randomUUID?.() ??
  `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;

// ── Which replies are real answers from the Manual ─────────────────────────────
// The backend tags every SSE event with a `source`. Only these sources are answers
// taken from the Manual. Refusals ("no-evidence", "fallback", "ungrounded-fallback"),
// greetings and errors must not be labelled "According to the CPSU Faculty Manual".
const MANUAL_SOURCES = new Set(["qwen3", "extractive", "json-grounded-fallback", "cache"]);
const NOT_FOUND_RE = /couldn'?t find information related to your question/i;

function isManualAnswer(msg) {
  if (!msg || msg.isError || !msg.content) return false;
  if (msg.source) return MANUAL_SOURCES.has(msg.source);
  // Older saved chats have no source: fall back to the wording of the refusal.
  return !NOT_FOUND_RE.test(msg.content.slice(0, 300));
}

// ── Citation Parser ────────────────────────────────────────────────────────────
// The backend ends an answer with its citation as plain text, for example
//   "... 24 units. (Faculty Manual, p. 21)"
//   "... (Appendix A - Civil Service Code, p. 50)"      page ranges: "p. 19-20"
// Pull it off the end so it can be shown as a badge instead of inside the paragraph.
const CITE_RE = /\s*\(([^()]{3,80}),\s*pp?\.\s*(\d+(?:\s*[-–]\s*\d+)?)\)\s*$/;

function parseCitations(text) {
  if (!text) return { citations: [], cleanText: text };
  const m = text.match(CITE_RE);
  if (!m) return { citations: [], cleanText: text };
  return {
    citations: [{ label: m[1].trim(), page: m[2].replace(/\s+/g, "") }],
    cleanText: text.slice(0, m.index).trim(),
  };
}

// ── Mood Emoji ─────────────────────────────────────────────────────────────────
// Picks a friendly emoji from the start of the answer (yes / no / not found).
function getMood(text) {
  if (!text) return null;
  const t = text.trim(); if (/^\p{Extended_Pictographic}/u.test(t)) return null; // backend already added an emoji
  if (/^yes\b/i.test(t)) return "✅";
  if (/^no[,.!]/i.test(t)) return "🚫";
  if (
    /(not (found|mentioned|stated|specified|covered)|no (specific )?(information|mention|provision)|couldn'?t find|cannot find|unable to find)/i.test(
      t.slice(0, 300)
    )
  ) return "🔍";
  return null;
}

// ── Topic Emoji ────────────────────────────────────────────────────────────────
// Matches the emoji to what the answer is about (same set the backend prompt uses,
// so a topic never gets two different emojis). The topic with the most keyword
// hits in the first part of the answer wins.
const TOPIC_EMOJIS = [
  { emoji: "🎯", re: /\b(mission|vision|core values|philosophy|goals?)\b/gi },
  { emoji: "🗓️", re: /\b(leave|vacation|sick|maternity|paternity|sabbatical|absence)\b/gi },
  { emoji: "🎓", re: /\b(promotion|promoted|reclassification|upgrading|career advancement|academic ranks?|ranks?)\b/gi },
  { emoji: "📝", re: /\b(evaluation|evaluated|performance|ratings?|spms)\b/gi },
  { emoji: "💰", re: /(\b(salary|salaries|compensation|honorarium|allowances?|pay rates?|payment)\b|₱)/gi },
  { emoji: "🎁", re: /\b(benefits?|incentives?|privileges?|awards?)\b/gi },
  { emoji: "⚖️", re: /\b(grievances?|complaints?|appeals?|disciplinary)\b/gi },
  { emoji: "📋", re: /\b(duties|responsibilit(?:y|ies)|requirements?|qualifications?|eligibility)\b/gi },
  { emoji: "📚", re: /\b(teaching loads?|workload|preparations?|units?|contact hours?|overload|lecture|laboratory)\b/gi },
];

function getTopicEmoji(text) {
  const sample = (text || "").slice(0, 500);
  let best = null;
  let bestCount = 0;
  for (const t of TOPIC_EMOJIS) {
    const hits = sample.match(t.re);
    const count = hits ? hits.length : 0;
    if (count > bestCount) { best = t.emoji; bestCount = count; }
  }
  return best;
}

// Lead emoji for an answer: yes / no / not-found first, otherwise the topic.
function getLeadEmoji(text) {
  if (!text) return null;
  if (/^\p{Extended_Pictographic}/u.test(text.trim())) return null; // backend already added one
  return getMood(text) || getTopicEmoji(text);
}

// Emoji for a section header such as "REQUIREMENTS" or "Leave Benefits".
function headerEmoji(header) {
  if (/^\p{Extended_Pictographic}/u.test(header.trim())) return null;
  return getTopicEmoji(header);
}

// ── Content Formatter ──────────────────────────────────────────────────────────
function formatContent(text) {
  if (!text) return null;

  const { cleanText } = parseCitations(text);
  const lines = cleanText.split("\n");
  const mood = getLeadEmoji(cleanText);
  let moodUsed = false;
  const elements = [];
  let listBuffer  = [];
  let numBuffer   = [];
  let key = 0;

  const flushList = () => {
    if (!listBuffer.length) return;
    elements.push(
      <ul key={key++} className="response-list">
        {listBuffer.map((item, i) => (
          <li key={i} className="response-list-item">
            <span className="list-bullet">▸</span>
            <span>{inlineFormat(item)}</span>
          </li>
        ))}
      </ul>
    );
    listBuffer = [];
  };

  const flushNumList = () => {
    if (!numBuffer.length) return;
    elements.push(
      <ol key={key++} className="response-numlist">
        {numBuffer.map((item, i) => (
          <li key={i} className="response-numlist-item">
            <span className="list-num">{i + 1}</span>
            <span>{inlineFormat(item)}</span>
          </li>
        ))}
      </ol>
    );
    numBuffer = [];
  };

  lines.forEach(line => {
    const trimmed = line.trim();
    if (!trimmed) { flushList(); flushNumList(); return; }

    // Only the very first line of the answer gets the mood emoji
    if (elements.length === 0 && listBuffer.length === 0 && numBuffer.length === 0 &&
        (/^\d+\.\s+/.test(trimmed) || /^[-•*]\s+/.test(trimmed))) moodUsed = true;

    // Numbered list: "1. item". Procedures such as the grievance steps must keep their order.
    const numMatch = trimmed.match(/^(\d+)\.\s+(.+)/);
    if (numMatch) { flushList(); numBuffer.push(numMatch[2]); return; }

    // Bullet list: "- item", "• item", "* item"
    const bulletMatch = trimmed.match(/^[-•*]\s+(.+)/);
    if (bulletMatch) { flushNumList(); listBuffer.push(bulletMatch[1]); return; }

    // Section header: ALL CAPS or ends with ":"
    const isHeader =
      (/^[A-Z][^a-z]{2,}:?\s*$/.test(trimmed)) ||
      (trimmed.endsWith(":") && trimmed.length < 80 && !trimmed.includes("."));

    if (isHeader) {
      flushList(); flushNumList();
      elements.push(
        <p key={key++} className="response-section-header">
          {headerEmoji(trimmed) && <span className="response-mood">{headerEmoji(trimmed)}</span>}
          {trimmed.replace(/:$/, "")}
        </p>
      );
      return;
    }

    // Regular paragraph
    flushList(); flushNumList();
    const withMood = mood && !moodUsed;
    moodUsed = true;
    elements.push(
      <p key={key++} className="response-paragraph">
        {withMood && <span className="response-mood">{mood}</span>}
        {inlineFormat(trimmed)}
      </p>
    );
  });

  flushList();
  flushNumList();
  return elements;
}

// Handles **bold**, *italic*
function inlineFormat(text) {
  const parts = text.split(/(\*\*[^*]+\*\*|\*[^*]+\*)/g);
  return parts.map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**"))
      return <strong key={i}>{part.slice(2, -2)}</strong>;
    if (part.startsWith("*") && part.endsWith("*"))
      return <em key={i}>{part.slice(1, -1)}</em>;
    return part;
  });
}

// ── Citation Badge Component ───────────────────────────────────────────────────
// Only rendered for real Manual answers (see isManualAnswer).
function CitationBar({ content }) {
  const { citations } = parseCitations(content || "");

  return (
    <div className="metadata-bar">
      <span className="meta-tag source-tag">📖 CPSU FACULTY MANUAL</span>
      {citations.map((c, i) => (
        <span key={i} className="meta-tag page-tag">
          📄 {c.label && c.label !== "Faculty Manual" ? `${c.label}, ` : ""}Page {c.page}
        </span>
      ))}
    </div>
  );
}

// ── SSE Line Parser ────────────────────────────────────────────────────────────
// Robust: handles partial chunks and multiple events in one read.
// Returns the text pieces and the backend's `source` tag for the reply.
function parseSSELines(raw) {
  const tokens = [];
  let source = null;
  const lines = raw.split("\n");
  for (const line of lines) {
    if (!line.startsWith("data: ")) continue;
    try {
      const data = JSON.parse(line.slice(6).trim());
      if (data.content) tokens.push(data.content);
      if (data.source) source = data.source;
    } catch {}
  }
  return { tokens, source };
}

// ─────────────────────────────────────────────────────────────────────────────

const Chat = forwardRef(({ sidebarInput, setSidebarInput, setChatHistory, setActiveChatId }, ref) => {
  const [messages,    setMessages]    = useState([]);
  const [input,       setInput]       = useState("");
  const [loading,     setLoading]     = useState(false);
  const [hasMessages, setHasMessages] = useState(false);
  const [statusText, setStatusText] = useState("");

  const inputRef          = useRef("");
  const loadingRef        = useRef(false);
  const messagesEndRef    = useRef(null);
  const setChatHistoryRef = useRef(setChatHistory);
  const sessionIdRef      = useRef(null);   // backend session: keeps follow-up context
  const activeChatIdRef   = useRef(null);   // sidebar entry the conversation belongs to
  const abortCtrlRef      = useRef(null);   // for cancelling in-flight requests
  if (sessionIdRef.current === null) sessionIdRef.current = newId();

  useEffect(() => { setChatHistoryRef.current = setChatHistory; }, [setChatHistory]);
  useEffect(() => { inputRef.current = input; }, [input]);
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  // Update the newest bot message, both on screen and in the saved chat history.
  const patchBotMessage = (chatId, patch) => {
    const apply = (msgs) => {
      const lastBot = msgs.map(m => m.sender).lastIndexOf("bot");
      if (lastBot === -1) return msgs;
      const out = [...msgs];
      out[lastBot] = { ...out[lastBot], ...patch };
      return out;
    };

    // Don't touch the screen if the person has switched to another chat meanwhile.
    if (activeChatIdRef.current === chatId) setMessages(prev => apply(prev));

    setChatHistoryRef.current(prev =>
      prev.map(c => (c.id === chatId ? { ...c, messages: apply(c.messages) } : c))
    );
  };

  const doSend = async (question) => {
    question = (question ?? inputRef.current).trim();
    if (!question || loadingRef.current) return;

    // Cancel any previous in-flight request
    if (abortCtrlRef.current) abortCtrlRef.current.abort();
    abortCtrlRef.current = new AbortController();

    const userMsg = { sender: "user", text: question };
    const botMsg  = { sender: "bot",  intro: "According to the CPSU Faculty Manual:", content: "", source: null };

    // One sidebar entry per conversation: the first question creates it, later questions join it.
    const isNewChat = !activeChatIdRef.current;
    const chatId = isNewChat ? Date.now().toString() : activeChatIdRef.current;
    activeChatIdRef.current = chatId;

    setMessages(prev => [...prev, userMsg, botMsg]);
    setHasMessages(true);
    setLoading(true);
    setStatusText("📖 KALAW is reading the Faculty Manual…");
    loadingRef.current = true;
    setInput("");
    inputRef.current = "";
    if (setSidebarInput) setSidebarInput("");
    if (setActiveChatId) setActiveChatId(chatId);

    if (isNewChat) {
      setChatHistoryRef.current(prev => [
        {
          id: chatId,
          sessionId: sessionIdRef.current,
          title: question.length > 45 ? question.slice(0, 45) + "…" : question,
          messages: [userMsg, botMsg],
        },
        ...prev,
      ]);
    } else {
      setChatHistoryRef.current(prev =>
        prev.map(c => (c.id === chatId ? { ...c, messages: [...c.messages, userMsg, botMsg] } : c))
      );
    }

    try {
      const response = await fetch(`${API_URL}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, session_id: sessionIdRef.current }),
        signal: abortCtrlRef.current.signal,
      });

      if (!response.ok) {
        throw new Error(`Server error: ${response.status}`);
      }

      if (!response.body) {
        throw new Error("The server returned no response stream.");
      }

      setStatusText("✍️ KALAW is preparing the answer…");
      const reader = response.body.getReader();
      const decoder = new TextDecoder();

      let accumulated = "";
      let source = null;
      let buffer = "";

      const consume = (raw) => {
        const parsed = parseSSELines(raw);
        if (parsed.source) source = parsed.source;
        if (parsed.tokens.length) {
          accumulated += parsed.tokens.join("");
          setStatusText("💬 KALAW is responding…");
          patchBotMessage(chatId, { content: accumulated, source });
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });

        // Process complete SSE events; keep the incomplete tail for the next read
        const parts = buffer.split("\n\n");
        buffer = parts.pop() ?? "";
        consume(parts.join("\n\n"));
      }

      // Flush the decoder and process whatever is left in the buffer
      buffer += decoder.decode();
      if (buffer.trim()) consume(buffer);
    } catch (err) {
      if (err.name === "AbortError") {
        setStatusText("");
        return;
      }

      setStatusText("😕 KALAW could not complete the request.");
      // A deployed build without VITE_API_URL posts to its own origin and gets a 404.
      const missingApiUrl =
        !API_URL &&
        typeof window !== "undefined" &&
        !/^(localhost|127\.0\.0\.1|\[::1\])$/.test(window.location.hostname);
      const errMsg =
        "😕 Oops! I couldn't connect to the server. Please check your connection and try again." +
        (missingApiUrl ? " (This build has no VITE_API_URL set, so it cannot reach the backend.)" : "");

      patchBotMessage(chatId, { content: errMsg, isError: true, source: "error" });
    } finally {
      setLoading(false);
      loadingRef.current = false;
      setStatusText("");
    }
  };

  const doSendRef = useRef(doSend);
  useEffect(() => { doSendRef.current = doSend; });

  useImperativeHandle(ref, () => ({
    sendQuestion: (q) => doSendRef.current(q),
    newChat: () => {
      // Abort any ongoing stream first
      if (abortCtrlRef.current) abortCtrlRef.current.abort();
      setMessages([]);
      setHasMessages(false);
      setLoading(false);
      loadingRef.current = false;
      setStatusText("");
      setInput("");
      inputRef.current = "";
      activeChatIdRef.current = null;
      sessionIdRef.current = newId();
      setTimeout(() => {
        messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
        document.querySelector(".chat-input")?.focus();
      }, 50);
    },
    scrollToTop: () => {
      document.querySelector(".messages-container")?.scrollTo({ top: 0, behavior: "smooth" });
    },
    focusInput: () => { document.querySelector(".chat-input")?.focus(); },
    loadChat: (chatId, history) => {
      const found = history.find(c => c.id === chatId);
      if (!found) return;
      // A reply still streaming for another chat keeps writing into that chat's history only.
      setMessages(found.messages);
      setHasMessages(true);
      activeChatIdRef.current = chatId;
      // Reuse the backend session this chat was started with, so follow-ups keep their context.
      sessionIdRef.current = found.sessionId || chatId;
      if (setActiveChatId) setActiveChatId(chatId);
      setTimeout(() => { messagesEndRef.current?.scrollIntoView({ behavior: "smooth" }); }, 50);
    },
  }));

  return (
    <div className="chat-container">
      <div className="messages-container">

        {/* ── Welcome Screen ── */}
        {!hasMessages ? (
          <div className="welcome-screen">
            <div className="welcome-brand">
              <img src={Kalaw} alt="KALAW" className="welcome-logo" />
              <div className="welcome-brand-text">
                <h1 className="welcome-title">KALAW</h1>
                <p className="welcome-tagline">CPSU Faculty Manual Assistant</p>
              </div>
            </div>
            <div className="welcome-divider" />
            <p className="welcome-headline">How can I assist you today?</p>
            <p className="welcome-sub">Select a topic below or type your question to get started.</p>
            <div className="suggestion-grid">
              {SUGGESTIONS.map((s, i) => (
                <button
                  key={i}
                  className="suggestion-card"
                  onClick={() => doSendRef.current(s.question)}
                >
                  <span className="suggestion-icon">{s.icon}</span>
                  <p className="suggestion-title">{s.title}</p>
                  <p className="suggestion-desc">{s.desc}</p>
                </button>
              ))}
            </div>
          </div>

        ) : (
          <>
            {messages.map((msg, i) => (
              <div key={i} className={`message-wrapper ${msg.sender}`}>

                {msg.sender === "bot" ? (
                  <div className="bot-row">
                    <span className="bot-avatar">
                      <img src={Kalaw} alt="KALAW" />
                    </span>
                    <div className="bot-message">

                      {/* ── Citation bar + intro: only for answers that really come from the Manual ── */}
                      {isManualAnswer(msg) && <CitationBar content={msg.content} />}
                      {msg.intro && isManualAnswer(msg) && (
                        <p className="bot-intro-text">{msg.intro}</p>
                      )}

                      {/* ── Formatted answer body ── */}
                      {msg.content ? (
                        <div className={`response-body ${msg.isError ? "response-error" : ""}`}>
                          {formatContent(msg.content)}
                        </div>
                      ) : (
                        /* Nothing arrived: say so once loading has finished */
                        !loading && (
                          <p className="response-paragraph empty-response">
                            🤔 Hmm, I didn't get a response. Please try asking again.
                          </p>
                        )
                      )}

                    </div>
                  </div>
                ) : (
                  <div className="user-query-container">
                    <p className="user-query-text">{msg.text}</p>
                  </div>
                )}

              </div>
            ))}

            {/* ── Loading indicator ── */}
            {loading && (
              <div className="message-wrapper bot">
                <div className="loading-indicator">
                  <div className="dot-pulse">
                    <span /><span /><span />
                  </div>
                  <span>{statusText || "📖 KALAW is reading the Faculty Manual…"}</span>
                </div>
              </div>
            )}
          </>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* ── Input Area ── */}
      <div className="input-wrapper">
        <div className="input-area">
          <input
            type="text"
            value={input}
            onChange={e => { setInput(e.target.value); inputRef.current = e.target.value; }}
            onKeyDown={e => e.key === "Enter" && !loading && doSendRef.current()}
            placeholder={loading ? "Waiting for KALAW…" : "Ask a question about faculty policies…"}
            className="chat-input"
            disabled={loading}
          />
          <button
            onClick={() => doSendRef.current()}
            className="chat-send-btn"
            disabled={loading || !input.trim()}
            aria-label="Send question"
          >
            {loading ? "…" : "➤"}
          </button>
        </div>
        <p className="input-footnote">Responses are based on the official CPSU Faculty Manual</p>
      </div>
    </div>
  );
});

export default Chat;