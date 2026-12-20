# 385. 迷你语法分析器

中等 · 算法 · [原题](https://leetcode.cn/problems/mini-parser/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../384/README.md) · [下一题](../386/README.md)

把嵌套整数列表的字符串表示还原为题目提供的 NestedInteger 对象。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/mini-parser/submissions/764046896/) | 58/58 | 10 ms | 78.08% | 21.5 MB | 63.01% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按方括号维护当前列表，用分隔符结束数字

遇到左括号就创建列表并压栈，栈顶表示当前正在填写的对象。数字只记起点，直到逗号或右括号出现才转成整数。右括号闭合时把完整列表交给父列表。

### 为什么成立

栈中按由外向内的顺序保存所有未闭合列表。每个整数在结束时恰好加入最内层，右括号再结束这一层，因此还原顺序与嵌套关系都不变。h 为嵌套深度。

时间复杂度为 `O(n)`，辅助空间为 `O(h)`。

### 边界条件

单独一个整数没有外层括号，要直接构造整数对象。空列表不产生数字，负号属于紧随其后的数字片段。

### Python 3

```python
class Solution:
    def deserialize(self, s):
        if s[0] != "[":
            return NestedInteger(int(s))
        stack = []
        start = None
        for i, ch in enumerate(s):
            if ch == "[":
                stack.append(NestedInteger())
            elif ch in "],":
                if start is not None:
                    stack[-1].add(NestedInteger(int(s[start:i])))
                    start = None
                if ch == "]":
                    root = stack.pop()
                    if stack:
                        stack[-1].add(root)
            elif start is None:
                start = i
        return root
```

## C++ 与 Java 的实现细节

遇到左括号新建空列表，遇到右括号把刚结束的列表挂到上一层。遇到数字就连同可能的负号一次读完。字符扫描 O(n)，显式栈深度 O(h)。C++ 的平台接口若深拷贝子列表，额外成本取决于嵌套层数。

### C++

```cpp
class Solution {
public:
    NestedInteger deserialize(string s) {
        if (s[0] != '[') return NestedInteger(stoi(s));
        vector<NestedInteger> stack;
        for (int i = 0; i < s.size();) {
            char c = s[i++];
            if (c == '[')
                stack.emplace_back();
            else if (c == ']') {
                if (stack.size() == 1) return stack.back();
                stack[stack.size() - 2].add(stack.back());
                stack.pop_back();
            } else if (c != ',') {
                int start = i - 1;
                while (i < s.size() && isdigit(s[i]))
                    i++;
                stack.back().add(NestedInteger(stoi(s.substr(start, i - start))));
            }
        }
        return NestedInteger();
    }
};
```

### Java

```java
class Solution {
    public NestedInteger deserialize(String s) {
        if (s.charAt(0) != '[') return new NestedInteger(Integer.parseInt(s));
        Deque<NestedInteger> st = new ArrayDeque<>();
        for (int i = 0; i < s.length();) {
            char c = s.charAt(i++);
            if (c == '[')
                st.push(new NestedInteger());
            else if (c == ']') {
                NestedInteger val = st.pop();
                if (st.isEmpty()) return val;
                st.peek().add(val);
            } else if (c != ',') {
                int start = i - 1;
                while (i < s.length() && Character.isDigit(s.charAt(i)))
                    i++;
                st.peek().add(new NestedInteger(Integer.parseInt(s, start, i, 10)));
            }
        }
        return new NestedInteger();
    }
}
```

## 本地复核

Python 3 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
