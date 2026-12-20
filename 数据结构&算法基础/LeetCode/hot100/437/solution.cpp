class Solution {
    int visit(TreeNode* p, long long sum, int target, unordered_map<long long, int>& count) {
        if (!p) return 0;
        sum += p->val;
        auto it = count.find(sum - target);
        int ans = it == count.end() ? 0 : it->second;
        ++count[sum];
        ans += visit(p->left, sum, target, count);
        ans += visit(p->right, sum, target, count);
        if (--count[sum] == 0) count.erase(sum);
        return ans;
    }

public:
    int pathSum(TreeNode* root, int targetSum) {
        unordered_map<long long, int> count{{0, 1}};
        return visit(root, 0, targetSum, count);
    }
};
