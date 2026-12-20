class ValidWordAbbr {
    private final Map<String, String> seen = new HashMap<>();
    private String abbr(String w) {
        int n = w.length();
        return n <= 2 ? w : w.charAt(0) + Integer.toString(n - 2) + w.charAt(n - 1);
    }
    public ValidWordAbbr(String[] dictionary) {
        for (String w : dictionary)
            seen.merge(abbr(w), w, (a, b) -> a.equals(b) ? a : "");
    }
    public boolean isUnique(String word) {
        String prev = seen.get(abbr(word));
        return prev == null || prev.equals(word);
    }
}
