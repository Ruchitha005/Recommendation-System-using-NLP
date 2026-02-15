function getMovies() {
    let keyword = document.getElementById("keyword").value.trim();

    if (!keyword) {
        alert("Please enter a keyword");
        return;
    }

    window.location.href = `/results.html?keyword=${encodeURIComponent(keyword)}`;
}
