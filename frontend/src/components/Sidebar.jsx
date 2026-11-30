import React, { useState, useEffect, useRef } from "react";
import "../styles/Layout.css";

const COMMON_QUESTIONS = [
  { icon: "🎓", text: "How can I qualify for a faculty promotion?" },
  { icon: "📚", text: "How many hours am I expected to teach each week?" },
  { icon: "📝", text: "How do I file a grievance?" },
];

const Sidebar = ({
  isOpen,
  handleSendQuestion,
  chatHistory = [],
  activeChatId = null,
  onNewChat,
  onLoadChat,
  onDeleteChat,
  onRenameChat,
}) => {
  const [menuOpenId, setMenuOpenId] = useState(null);
  const [alertState, setAlertState] = useState({ visible: false, chatId: null, chatTitle: "" });
  const menuRef = useRef(null);

  // Close three-dot menu when clicking outside
  useEffect(() => {
    const handleClickOutside = (e) => {
      if (menuRef.current && !menuRef.current.contains(e.target)) {
        setMenuOpenId(null);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  const handleDeleteClick = (chat) => {
    setAlertState({ visible: true, chatId: chat.id, chatTitle: chat.title });
    setMenuOpenId(null);
  };

  const confirmDelete = () => {
    onDeleteChat(alertState.chatId);
    setAlertState({ visible: false, chatId: null, chatTitle: "" });
  };

  const cancelDelete = () => {
    setAlertState({ visible: false, chatId: null, chatTitle: "" });
  };

  return (
    <>
      <div className={`sidebar ${isOpen ? "open" : ""}`}>
        <button className="new-chat-btn" onClick={onNewChat}>✨ Start a new chat</button>

        {/* Common Questions */}
        <div className="sidebar-container">
          <div className="sidebar-examples">
            <h4>Not sure where to start?</h4>
            {COMMON_QUESTIONS.map((q, i) => (
              <button
                key={i}
                className="sidebar-q"
                onClick={() => handleSendQuestion(q.text)}
                title={q.text}
              >
                <span className="sidebar-q-icon">{q.icon}</span>
                <span className="sidebar-q-text">{q.text}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="sidebar-divider" />

        {/* Recent Chats */}
        <div className="recent-container">
          <div className="recent-chats">
            <h4>Pick up where you left off</h4>
            {chatHistory.length === 0 ? (
              <div className="sidebar-empty">
                <span className="sidebar-empty-icon">🌱</span>
                <p>Nothing here yet. Ask me anything and your chats will show up here.</p>
              </div>
            ) : (
              <div ref={menuRef}>
                {chatHistory.map((chat) => (
                  <div
                    key={chat.id}
                    className={`sidebar-chat-item-wrapper ${activeChatId === chat.id ? "active" : ""}`}
                  >
                    <p
                      className={`sidebar-chat-item ${activeChatId === chat.id ? "active" : ""}`}
                      onClick={() => onLoadChat(chat.id)}
                      title={chat.title}
                    >
                      {chat.title}
                    </p>

                    {/* Three-dot menu */}
                    <div className="chat-menu-container">
                      <button
                        className="chat-menu-dot"
                        onClick={() =>
                          setMenuOpenId(menuOpenId === chat.id ? null : chat.id)
                        }
                        title="Actions"
                      >
                        •••
                      </button>

                      <div className={`chat-menu-mini ${menuOpenId === chat.id ? "open" : ""}`}>
                        <button onClick={() => handleDeleteClick(chat)}>Delete</button>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>

        <div className="sidebar-footer">
          <small>
            Hi, I'm Kalaw! Ask me about faculty policies, workloads, and career
            growth. I'm happy to help.
          </small>
        </div>
      </div>

      {/* Delete confirmation alert — rendered outside sidebar so it overlays everything */}
      {alertState.visible && (
        <div className="alert-overlay">
          <div className="alert-box">
            <p>
              Remove <strong>"{alertState.chatTitle}"</strong> from your chats?
              This can't be undone.
            </p>
            <div className="alert-buttons">
              <button className="alert-btn cancel" onClick={cancelDelete}>
                Keep it
              </button>
              <button className="alert-btn confirm" onClick={confirmDelete}>
                Delete
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
};

export default Sidebar;