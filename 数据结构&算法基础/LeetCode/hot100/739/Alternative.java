class Solution {
    public int[] dailyTemperatures(int[] temperatures) {
        int n = temperatures.length, highest = -1;
        int[] answer = new int[n];
        for (int i = n - 1; i >= 0; --i) {
            int x = temperatures[i];
            if (x >= highest) {
                highest = x;
                continue;
            }
            int j = i + 1;
            while (temperatures[j] <= x)
                j += answer[j];
            answer[i] = j - i;
        }
        return answer;
    }
}
