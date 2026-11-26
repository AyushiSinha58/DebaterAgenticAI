
const debateForm = document.getElementById("debateForm");
const usernameInput = document.getElementById("username");

debateForm.addEventListener("submit", function (event) {
    event.preventDefault();

    const username = usernameInput.value.trim();

    if (!username) {
        usernameInput.focus();
        return;
    }

    const params = new URLSearchParams({
        username: username
    });

    window.location.href = `lobby.html?${params.toString()}`;
});
