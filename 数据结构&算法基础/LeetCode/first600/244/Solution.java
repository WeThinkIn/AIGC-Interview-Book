class WordDistance {
    private final Map<String, List<Integer>> pos = new HashMap<>();
    public WordDistance(String[] wordsDict) {
        for (int i = 0; i < wordsDict.length; i++)
            pos.computeIfAbsent(wordsDict[i], k -> new ArrayList<>()).add(i);
    }
    public int shortest(String word1, String word2) {
        var a = pos.get(word1);
        var b = pos.get(word2);
        int i = 0, j = 0, best = Integer.MAX_VALUE;
        while (i < a.size() && j < b.size()) {
            int x = a.get(i), y = b.get(j);
            best = Math.min(best, Math.abs(x - y));
            if (x < y)
                i++;
            else
                j++;
        }
        return best;
    }
}
