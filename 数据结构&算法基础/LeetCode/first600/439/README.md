# 439. 三元表达式解析器

中等 · 算法 · [原题](https://leetcode.cn/problems/ternary-expression-parser/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../438/README.md) · [下一题](../440/README.md)

求一位数字和布尔值组成的嵌套三元表达式的结果。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0400-0499/0439.Ternary%20Expression%20Parser/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 从右向左归约条件表达式

逆序扫描，略过分隔冒号。遇到条件字符且栈顶是问号时，弹出两个已经求值的分支，压入选中的结果。

### 为什么成立

右结合使两个分支在遇到条件前都已归约成单值。逆序入栈后真分支更靠近栈顶，弹出顺序正好对应语义。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

独立的 T 或 F 也可以是叶子，只有问号位于栈顶时才执行选择。

### Python 3

```python
class Solution:
    def parseTernary(self, expression):
        stack = []
        for c in reversed(expression):
            if stack and stack[-1] == "?":
                stack.pop()
                yes = stack.pop()
                no = stack.pop()
                stack.append(yes if c == "T" else no)
            elif c != ":":
                stack.append(c)
        return stack[-1]
```

## C++ 与 Java 的实现细节

从右向左扫描利用条件表达式的右结合性。遇到问号时两条分支已各自化简为栈顶的一个字符，按左侧条件二选一即可。时间 O(n)，辅助空间 O(n)。

### C++

```cpp
class Solution {
public:
    string parseTernary(string expression) {
        string st;
        for (int i = (int)expression.size() - 1; i >= 0; i--) {
            char c = expression[i];
            if (c == ':') continue;
            if (c == '?') {
                char a = st.back();
                st.pop_back();
                char b = st.back();
                st.back() = expression[--i] == 'T' ? a : b;
            } else
                st.push_back(c);
        }
        return st;
    }
};
```

### Java

```java
class Solution {
    public String parseTernary(String expression) {
        char[] st = new char[expression.length()];
        int k = 0;
        for (int i = expression.length() - 1; i >= 0; i--) {
            char c = expression.charAt(i);
            if (c == ':') continue;
            if (c == '?') {
                char a = st[--k], b = st[k - 1];
                st[k - 1] = expression.charAt(--i) == 'T' ? a : b;
            } else
                st[k++] = c;
        }
        return String.valueOf(st[0]);
    }
}
```

## 本地复核

Python 3 通过 120 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
