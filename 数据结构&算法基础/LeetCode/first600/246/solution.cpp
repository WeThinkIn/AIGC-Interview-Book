class Solution {
public:
    bool isStrobogrammatic(string num) {
        const string rev = "01----9-86";
        for (int i = 0, j = (int)num.size() - 1; i <= j; i++, j--)
            if (rev[num[i] - '0'] != num[j]) return false;
        return true;
    }
};
