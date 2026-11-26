
const params = new URLSearchParams(window.location.search);

// Retrieve username from homepage
const username = params.get("username")?.trim() || "Guest";

// Display username
document.getElementById("username").textContent = username;

// Handle topic selection
const topicCards = document.querySelectorAll(".topic-card");

topicCards.forEach((card) => {
    card.addEventListener("click", () => {
        const topicId = card.dataset.id;
        const topic = card.dataset.topic;

        const debateParams = new URLSearchParams({
            username: username,
            topic_id: topicId,
            topic: topic
        });

        window.location.href = `debate.html?${debateParams.toString()}`;
    });
});
