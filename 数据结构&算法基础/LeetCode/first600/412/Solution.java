class Solution {
    public List<String> fizzBuzz(int n) {
        List<String> ans = new ArrayList<>(n);
        for (int i = 1; i <= n; i++)
            ans.add(i % 15 == 0  ? "FizzBuzz"
                    : i % 3 == 0 ? "Fizz"
                    : i % 5 == 0 ? "Buzz"
                                 : Integer.toString(i));
        return ans;
    }
}
