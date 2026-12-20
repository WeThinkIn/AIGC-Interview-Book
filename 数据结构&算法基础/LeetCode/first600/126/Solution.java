class Solution {
    private void gather(String s, String start, Map<String, List<String>> prev,
        Deque<String> path, List<List<String>> out) {
        path.addFirst(s);
        if (s.equals(start))
            out.add(new ArrayList<>(path));
        else if (prev.containsKey(s))
            for (String x : prev.get(s)) gather(x, start, prev, path, out);
        path.removeFirst();
    }
    public List<List<String>> findLadders(
        String beginWord, String endWord, List<String> wordList) {
        Set<String> unused = new HashSet<>(wordList), level = new HashSet<>();
        Map<String, List<String>> prev = new HashMap<>();
        List<List<String>> out = new ArrayList<>();
        if (!unused.contains(endWord))
            return out;
        level.add(beginWord);
        unused.remove(beginWord);
        while (!level.isEmpty() && !level.contains(endWord)) {
            Set<String> next = new HashSet<>();
            for (String s : level) {
                char[] t = s.toCharArray();
                for (int i = 0; i < t.length; i++) {
                    for (char c = 'a'; c <= 'z'; c++) {
                        t[i] = c;
                        String v = new String(t);
                        if (unused.contains(v)) {
                            prev.computeIfAbsent(v, k -> new ArrayList<>()).add(s);
                            next.add(v);
                        }
                    }
                    t[i] = s.charAt(i);
                }
            }
            unused.removeAll(next);
            level = next;
        }
        gather(endWord, beginWord, prev, new ArrayDeque<>(), out);
        return out;
    }
}
