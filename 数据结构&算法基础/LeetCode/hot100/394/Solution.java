class Solution {
    public String decodeString(String s) {
        Deque<StringBuilder> words = new ArrayDeque<>();
        Deque<Integer> counts = new ArrayDeque<>();
        StringBuilder current = new StringBuilder();
        int times = 0;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c >= '0' && c <= '9')
                times = times * 10 + c - '0';
            else if (c == '[') {
                words.push(current);
                counts.push(times);
                current = new StringBuilder();
                times = 0;
            } else if (c == ']') {
                StringBuilder before = words.pop();
                for (int k = counts.pop(); k > 0; k--) before.append(current);
                current = before;
            } else
                current.append(c);
        }
        return current.toString();
    }
}
