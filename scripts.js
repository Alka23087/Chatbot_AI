const selectInput = document.getElementById("user-input");
    const sendBtn = document.querySelector("button");

    window.onload = () => {
        addMessage(
            "Hello! 👋 Please select a question from the menu to get college information.",
            "bot"
        );
    };

    // Enable/disable send button
    selectInput.addEventListener("change", () => {
        sendBtn.disabled = selectInput.value === "";
    });

    // Listen for Enter key
    selectInput.addEventListener("keydown", (event) => {
        if (event.key === "Enter" && selectInput.value !== "") {
            sendMessage();
        }
    });

    function sendMessage() {
        let msg = selectInput.value;
        if (!msg) return;

        addMessage(msg, "user");

        fetch("/get", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({msg: msg})
        })
        .then(res => res.json())
        .then(data => addMessage(data.reply, "bot"));

        selectInput.selectedIndex = 0; // Reset selection
        sendBtn.disabled = true;
    }

    function addMessage(text, sender) {
        let chatBox = document.getElementById("chat-box");
        let message = document.createElement("div");
        message.classList.add("message", sender);
        message.innerText = text;
        chatBox.appendChild(message);
        chatBox.scrollTop = chatBox.scrollHeight;
    }