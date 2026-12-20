class Solution {
    public int[] dailyTemperatures(int[] temperatures) {
        int n = temperatures.length;
        int[] answer = new int[n], pending = new int[Math.min(n, 71)];
        int size = 0;
        for (int i = n - 1; i >= 0; --i) {
            while (size > 0 && temperatures[pending[size - 1]] <= temperatures[i])
                --size;
            if (size > 0) answer[i] = pending[size - 1] - i;
            pending[size++] = i;
        }
        return answer;
    }
}
