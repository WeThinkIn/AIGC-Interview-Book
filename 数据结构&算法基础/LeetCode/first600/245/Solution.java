class Solution {
    public int shortestWordDistance(String[] wordsDict, String word1, String word2) {
        int last = -1, best = wordsDict.length;
        for (int i = 0; i < wordsDict.length; i++) {
            if (!wordsDict[i].equals(word1) && !wordsDict[i].equals(word2)) continue;
            if (last >= 0 && (word1.equals(word2) || !wordsDict[i].equals(wordsDict[last])))
                best = Math.min(best, i - last);
            last = i;
        }
        return best;
    }
}
