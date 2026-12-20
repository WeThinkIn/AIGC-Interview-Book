class Solution {
public:
    int kthSmallest(TreeNode* root, int k) {
        int answer = 0;
        while (root) {
            if (root->left) {
                auto p = root->left;
                while (p->right && p->right != root)
                    p = p->right;
                if (!p->right) {
                    p->right = root;
                    root = root->left;
                    continue;
                }
                p->right = nullptr;
            }
            if (--k == 0) answer = root->val;
            root = root->right;
        }
        return answer;
    }
};
