class Solution {
    public List<Integer> lexicalOrder(int n) {
        List<Integer> out = new ArrayList<>(n);
        int x = 1;
        for (int i = 0; i < n; i++) {
            out.add(x);
            if (x <= n / 10)
                x *= 10;
            else {
                while (x % 10 == 9 || x >= n)
                    x /= 10;
                x++;
            }
        }
        return out;
    }
}
