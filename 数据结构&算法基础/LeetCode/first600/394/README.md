# 394. 字符串解码

中等 · 算法 · [原题](https://leetcode.cn/problems/decode-string/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../393/README.md) · [下一题](../395/README.md)

展开形如 k[片段] 的重复编码，片段内可以继续嵌套，倍数可能有多位。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/decode-string/submissions/764029927/) | 36/36 | 0 ms | 100.00% | 19.2 MB | 32.89% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 把每层的重复次数与外部片段一起压栈

数字按十进制累积。遇到左括号时保存当前倍数和外部片段列表，在新层重新开始。遇到右括号时把本层片段拼起来并重复指定次数，作为一个完整片段放回外层。

### 为什么成立

栈按尚未闭合的括号层次保存上下文，每次出栈只还原最近未闭合的那一层。B 为各次拼接和展开写入的字符总量，L 为最终输出长度。嵌套时同一批字符可能被多次复制。

时间复杂度为 `O(n + B)`，辅助空间为 `O(n + L)`。

### 边界条件

例如 2[a3[b]] 的内部先展开为 bbb，再拼成 abbb 重复两次。倍数必须支持多位，不能逐个数字单独入栈。

### Python 3

```python
class Solution:
    def decodeString(self, s):
        stack = []
        count, parts = 0, []
        for ch in s:
            if ch.isdigit():
                count = count * 10 + int(ch)
            elif ch == "[":
                stack.append((count, parts))
                count, parts = 0, []
            elif ch == "]":
                repeat, before = stack.pop()
                before.append("".join(parts) * repeat)
                parts = before
            else:
                parts.append(ch)
        return "".join(parts)
```

## C++ 与 Java 的实现细节

遇到左括号保存外层前缀和完整重复次数，遇到右括号才展开内层字符串。时间取决于输入长和各层实际写入的字符总数，空间 O(输出长度+嵌套深度)。

### C++

```cpp
class Solution {
public:
    string decodeString(string s) {
        vector<pair<string, int>> frames;
        int times = 0;
        string cur;
        for (char c : s) {
            if (isdigit(c))
                times = times * 10 + c - '0';
            else if (c == '[') {
                frames.emplace_back(move(cur), times);
                cur.clear();
                times = 0;
            } else if (c == ']') {
                auto& [before, k] = frames.back();
                before.reserve(before.size() + k * cur.size());
                while (k--) before += cur;
                cur = move(before);
                frames.pop_back();
            } else
                cur += c;
        }
        return cur;
    }
};
```

### Java

```java
class Solution {
    public String decodeString(String s) {
        Deque<StringBuilder> words = new ArrayDeque<>();
        Deque<Integer> counts = new ArrayDeque<>();
        StringBuilder current = new StringBuilder();
        int times = 0;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c >= '0' && c <= '9')
                times = times * 10 + c - '0';
            else if (c == '[') {
                words.push(current);
                counts.push(times);
                current = new StringBuilder();
                times = 0;
            } else if (c == ']') {
                StringBuilder before = words.pop();
                for (int k = counts.pop(); k > 0; k--) before.append(current);
                current = before;
            } else
                current.append(c);
        }
        return current.toString();
    }
}
```

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
