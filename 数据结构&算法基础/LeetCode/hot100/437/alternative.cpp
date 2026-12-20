class Solution {
    long long keys[2048];
    bool used[2048];
    int counts[2048];
    int slot(long long x) {
        auto h = static_cast<unsigned long long>(x) * 0x9e3779b97f4a7c15ULL;
        int i = h >> 53;
        while (used[i] && keys[i] != x)
            i = (i + 1) & 2047;
        return i;
    }
    int paths(TreeNode* node, long long total, int goal) {
        if (!node) return 0;
        total += node->val;
        int answer = counts[slot(total - goal)];
        int i = slot(total);
        keys[i] = total;
        used[i] = true;
        ++counts[i];
        answer += paths(node->left, total, goal);
        answer += paths(node->right, total, goal);
        --counts[i];
        return answer;
    }

public:
    int pathSum(TreeNode* root, int targetSum) {
        fill(begin(used), end(used), false);
        fill(begin(counts), end(counts), 0);
        used[0] = true;
        keys[0] = 0;
        counts[0] = 1;
        return paths(root, 0, targetSum);
    }
};
