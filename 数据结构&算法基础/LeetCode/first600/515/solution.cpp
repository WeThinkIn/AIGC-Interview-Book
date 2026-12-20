class Solution {
public:
    vector<int> largestValues(TreeNode* root) {
        vector<int> out;
        if (!root) return out;
        queue<TreeNode*> q;
        q.push(root);
        while (!q.empty()) {
            int k = q.size(), best = INT_MIN;
            while (k--) {
                auto p = q.front();
                q.pop();
                best = max(best, p->val);
                if (p->left) q.push(p->left);
                if (p->right) q.push(p->right);
            }
            out.push_back(best);
        }
        return out;
    }
};
