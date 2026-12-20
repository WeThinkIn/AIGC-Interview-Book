class Solution {
    public int largestRectangleArea(int[] heights) {
        int n = heights.length;
        int[] first = new int[n], value = new int[n];
        int top = 0, answer = 0;
        for (int i = 0; i <= n; i++) {
            int h = i == n ? 0 : heights[i], start = i;
            while (top > 0 && value[top - 1] > h) {
                --top;
                start = first[top];
                int area = value[top] * (i - start);
                if (area > answer) answer = area;
            }
            if (h > 0 && (top == 0 || value[top - 1] < h)) {
                value[top] = h;
                first[top++] = start;
            }
        }
        return answer;
    }
}
