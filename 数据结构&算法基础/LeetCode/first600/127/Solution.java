class Solution {
    public int ladderLength(String beginWord, String endWord, List<String> wordList) {
        Set<String> words = new HashSet<>(wordList);
        if (!words.contains(endWord))
            return 0;
        Set<String> left = new HashSet<>(), right = new HashSet<>();
        left.add(beginWord);
        right.add(endWord);
        words.remove(beginWord);
        words.remove(endWord);
        int step = 1;
        while (!left.isEmpty() && !right.isEmpty()) {
            if (left.size() > right.size()) {
                Set<String> tmp = left;
                left = right;
                right = tmp;
            }
            step++;
            Set<String> next = new HashSet<>();
            for (String word : left) {
                char[] a = word.toCharArray();
                for (int i = 0; i < a.length; i++) {
                    char old = a[i];
                    for (char c = 'a'; c <= 'z'; c++) {
                        a[i] = c;
                        String s = new String(a);
                        if (right.contains(s))
                            return step;
                        if (words.remove(s))
                            next.add(s);
                    }
                    a[i] = old;
                }
            }
            left = next;
        }
        return 0;
    }
}
