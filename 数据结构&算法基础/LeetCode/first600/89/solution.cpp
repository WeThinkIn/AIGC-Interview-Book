class Solution {
public:
    vector<int> grayCode(int n) {
        vector<int> out(1 << n);
        for (int i = 0; i < out.size(); i++) out[i] = i ^ (i >> 1);
        return out;
    }
};
