class Solution {
    public List<String> wordBreak(String s, List<String> wordDict) {
        int n = s.length(), width = 0;
        Set<String> dict = new HashSet<>(wordDict);
        for (String w : wordDict) width = Math.max(width, w.length());
        List<List<String>> dp = new ArrayList<>();
        for (int i = 0; i <= n; i++) dp.add(new ArrayList<>());
        dp.get(n).add("");
        for (int i = n - 1; i >= 0; i--)
            for (int j = i + 1; j <= n && j <= i + width; j++) {
                if (dp.get(j).isEmpty())
                    continue;
                String word = s.substring(i, j);
                if (!dict.contains(word))
                    continue;
                for (String rest : dp.get(j))
                    dp.get(i).add(rest.isEmpty() ? word : word + " " + rest);
            }
        return dp.get(0);
    }
}
