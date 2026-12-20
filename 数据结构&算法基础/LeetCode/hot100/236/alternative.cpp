class Solution {
public:
    TreeNode* lowestCommonAncestor(TreeNode* root, TreeNode* p, TreeNode* q) {
        vector<TreeNode*> path;
        TreeNode* done = nullptr;
        int candidate = -1;
        while (root || !path.empty()) {
            if (root) {
                if (root == p || root == q) {
                    if (candidate >= 0) return path[candidate];
                    candidate = path.size();
                }
                path.push_back(root);
                root = root->left;
            } else {
                TreeNode* x = path.back();
                if (x->right && done != x->right) {
                    root = x->right;
                    continue;
                }
                done = x;
                path.pop_back();
                if (candidate == int(path.size())) --candidate;
            }
        }
        return nullptr;
    }
};
