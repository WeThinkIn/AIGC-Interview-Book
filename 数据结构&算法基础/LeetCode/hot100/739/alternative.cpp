class Solution {
public:
    vector<int> dailyTemperatures(vector<int>& temperatures) {
        int n = temperatures.size(), highest = -1;
        vector<int> answer(n);
        for (int i = n - 1; i >= 0; --i) {
            if (temperatures[i] >= highest) {
                highest = temperatures[i];
                continue;
            }
            int j = i + 1;
            while (temperatures[j] <= temperatures[i])
                j += answer[j];
            answer[i] = j - i;
        }
        return answer;
    }
};
