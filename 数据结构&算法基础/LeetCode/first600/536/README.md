# 536. 从字符串生成二叉树

中等 · 算法 · [原题](https://leetcode.cn/problems/construct-binary-tree-from-string/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../535/README.md) · [下一题](../537/README.md)

从带符号的整数和括号表示的子树恢复二叉树。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0536.Construct%20Binary%20Tree%20from%20String/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 单次扫描与祖先栈

读完整数后创建节点，按栈顶父节点已处理的孩子数选择左、右位置。右括号表示当前子树结束，弹出栈顶。

### 为什么成立

栈始终保存从根到当前未结束节点的路径。括号配对决定回退的层数，出现次序决定同一父节点下的左右位置。

时间复杂度为 `O(n)，n 为输入长度`，辅助空间为 `O(h)，h 为树高`。

### 边界条件

负号要与后续数字一起读取。空输入返回空，显式空括号只占据孩子位置，长链无需递归。

### Python 3

```python
class Solution:
    def str2tree(self, s):
        if not s:
            return None
        stack = []
        i = 0
        while i < len(s):
            if s[i] == "(":
                if s[i + 1] == ")":
                    stack[-1][1] += 1
                    i += 2
                else:
                    i += 1
            elif s[i] == ")":
                stack.pop()
                i += 1
            else:
                j = i + 1
                while j < len(s) and s[j].isdigit():
                    j += 1
                node = TreeNode(int(s[i:j]))
                if stack:
                    parent, count = stack[-1]
                    if count == 0:
                        parent.left = node
                    else:
                        parent.right = node
                    stack[-1][1] += 1
                stack.append([node, 0])
                i = j
        return stack[0][0]
```

## C++ 与 Java 的实现细节

显式栈保留尚未闭合的节点和下一孩子所在方向。遇到空括号也要消耗一个孩子位置，解析负数时把符号一并读入。时间 O(字符串长度)，栈空间 O(h)，深链不依赖递归栈。

### C++

```cpp
class Solution {
public:
    TreeNode* str2tree(string s) {
        if (s.empty()) return nullptr;
        vector<pair<TreeNode*, int>> st;
        for (int i = 0; i < s.size();) {
            if (s[i] == '(') {
                if (s[i + 1] == ')') {
                    st.back().second++;
                    i += 2;
                } else
                    i++;
            } else if (s[i] == ')') {
                st.pop_back();
                i++;
            } else {
                int j = i++;
                while (i < s.size() && isdigit(s[i]))
                    i++;
                auto node = new TreeNode(stoi(s.substr(j, i - j)));
                if (!st.empty()) {
                    auto& [p, count] = st.back();
                    if (count++ == 0)
                        p->left = node;
                    else
                        p->right = node;
                }
                st.emplace_back(node, 0);
            }
        }
        return st.front().first;
    }
};
```

### Java

```java
class Solution {
    private static class Frame {
        TreeNode node;
        int used;
        Frame(TreeNode p) {
            node = p;
        }
    }
    public TreeNode str2tree(String s) {
        if (s.isEmpty()) return null;
        Deque<Frame> st = new ArrayDeque<>();
        for (int i = 0; i < s.length();) {
            char c = s.charAt(i);
            if (c == '(') {
                if (s.charAt(i + 1) == ')') {
                    st.peek().used++;
                    i += 2;
                } else
                    i++;
            } else if (c == ')') {
                st.pop();
                i++;
            } else {
                int j = i++;
                while (i < s.length() && Character.isDigit(s.charAt(i)))
                    i++;
                TreeNode node = new TreeNode(Integer.parseInt(s, j, i, 10));
                if (!st.isEmpty()) {
                    Frame f = st.peek();
                    if (f.used++ == 0)
                        f.node.left = node;
                    else
                        f.node.right = node;
                }
                st.push(new Frame(node));
            }
        }
        return st.getLast().node;
    }
}
```

## 本地复核

Python 3 通过 5 项断言、C++ 通过 0 + 4 组、Java 通过 0 + 4 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
