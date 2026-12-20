class Solution {
    public List<String> generatePossibleNextMoves(String currentState) {
        List<String> out = new ArrayList<>();
        char[] a = currentState.toCharArray();
        for (int i = 1; i < a.length; i++)
            if (a[i] == '+' && a[i - 1] == '+') {
                a[i] = a[i - 1] = '-';
                out.add(new String(a));
                a[i] = a[i - 1] = '+';
            }
        return out;
    }
}
