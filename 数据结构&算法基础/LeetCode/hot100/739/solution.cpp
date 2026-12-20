class Solution {
public:
    vector<int> dailyTemperatures(vector<int>& temperatures) {
        int n = temperatures.size();
        vector<int> answer(n), pending;
        for (int i = n - 1; i >= 0; --i) {
            while (!pending.empty() && temperatures[pending.back()] <= temperatures[i])
                pending.pop_back();
            if (!pending.empty()) answer[i] = pending.back() - i;
            pending.push_back(i);
        }
        return answer;
    }
};
