class Solution {
    public List<Integer> findSubstring(String s, String[] words) {
        int len = words[0].length(), count = words.length, n = s.length();
        List<Integer> out = new ArrayList<>();
        if (n < len * count)
            return out;
        Map<String, Integer> id = new HashMap<>();
        int[] need = new int[count];
        for (String w : words) {
            int idx = id.computeIfAbsent(w, key -> id.size());
            need[idx]++;
        }
        for (int start = 0; start < len && start + count * len <= n; start++) {
            int[] seen = new int[id.size()];
            Deque<Integer> window = new ArrayDeque<>();
            for (int i = start; i + len <= n; i += len) {
                Integer k = id.get(s.substring(i, i + len));
                if (k == null) {
                    while (!window.isEmpty()) seen[window.remove()]--;
                    continue;
                }
                seen[k]++;
                window.add(k);
                while (seen[k] > need[k]) seen[window.remove()]--;
                if (window.size() == count)
                    out.add(i + len - count * len);
            }
        }
        return out;
    }
}
