class Solution {
public:
    void flatten(TreeNode* root) {
        if (!root) return;
        vector<TreeNode*> path{root};
        while (!path.empty()) {
            auto p = path.back();
            path.pop_back();
            if (p->right) path.push_back(p->right);
            if (p->left) path.push_back(p->left);
            p->left = nullptr;
            p->right = path.empty() ? nullptr : path.back();
        }
    }
};
