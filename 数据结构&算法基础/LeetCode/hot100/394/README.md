# 394. 字符串解码

Hot 100 · 第 71 题 · 栈

中等 · 算法 · [原题](https://leetcode.cn/problems/decode-string/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../155/README.md) · [下一题](../739/README.md)

展开形如 k[片段] 的重复编码，片段内可以继续嵌套，倍数可能有多位。

**数据范围与要求**　合法编码长 1 到 30 个字符，含小写英文字母、数字和方括号，重复次数为 1 到 300。解码结果最长 100,000 个字符。

Python 3 本次推荐[基础解](main.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[基础解](Solution.java)。与内存击败率最高的版本相比，时间击败率高 71.62 个百分点，内存击败率低 7.42 个百分点。若优先内存，可看[对照解](Alternative.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/decode-string/submissions/764029927/) | 36/36 | 0 ms | 100.00% | 19.2 MB | 32.89% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/decode-string/submissions/764236407/) | 36/36 | 0 ms | 100.00% | 19.4 MB | 5.94% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/decode-string/submissions/764185730/) | 36/36 | 1 ms | 38.33% | 9.5 MB | 33.48% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/decode-string/submissions/764236423/) | 36/36 | 0 ms | 100.00% | 8.8 MB | 93.29% |
| [C++ · 第三解](extended.cpp) | [官网通过](https://leetcode.cn/problems/decode-string/submissions/764237755/) | 36/36 | 0 ms | 100.00% | 9.5 MB | 33.90% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/decode-string/submissions/764185781/) | 36/36 | 1 ms | 88.55% | 43 MB | 14.05% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/decode-string/submissions/764236440/) | 36/36 | 3 ms | 16.93% | 42.7 MB | 21.48% |

</div>

## 把每层的重复次数与外部片段一起压栈

数字按十进制累积。遇到左括号时保存当前倍数和外部片段列表，在新层重新开始。遇到右括号时把本层片段拼起来并重复指定次数，作为一个完整片段放回外层。

### 手推一例

输入为 `s = "2[a3[b]]x"`。

输出 `"abbbabbbx"`。

先处理内层的 3[b]，得到 bbb，与外层已经读到的 a 合并成 abbb。外层重复两次，最后再接上括号外的 x。

### 为什么成立

栈按尚未闭合的括号层次保存上下文，每次出栈只还原最近未闭合的那一层。B 为各次拼接和展开写入的字符总量，L 为最终输出长度。嵌套时同一批字符可能被多次复制。

时间复杂度为 `O(n + B)`，辅助空间为 `O(n + L)`。

### 边界条件

例如 2[a3[b]] 的内部先展开为 bbb，再拼成 abbb 重复两次。倍数必须支持多位，不能逐个数字单独入栈。

### 如何选解法

设展开结果长 L，仅写出结果就要 O(L) 时间。嵌套结构中反复创建完整字符串会多次搬运内层文本。把已写内容保留在同一缓冲区，闭合括号时只补上剩余副本，可以减少分配。重复次数可能有多位，读到左括号时再结束计数。

### Python 3 · 基础解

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

## Python 3 · 只用一个输出缓冲区记录重复片段

左括号处压入当前输出长度和重复次数。遇到右括号时，对应的片段已经展开了一份，只需在末尾再复制剩下的次数。重复次数为一时不做切片。若输入长 n、解码后长 L，每个额外写出的字符只计入一次扩容，摊还时间 O(n+L)，空间 O(n+L)。题目仅有英文字母、数字及方括号，因而可安全使用单字节缓冲区。

### Python 3 · 对照解

```python
class Solution:
    def decodeString(self, s):
        parts = []
        buf = bytearray()
        repeat = 0
        for ch in s:
            if "0" <= ch <= "9":
                repeat = repeat * 10 + ord(ch) - 48
            elif ch == "[":
                parts.append((len(buf), repeat))
                repeat = 0
            elif ch == "]":
                start, copies = parts.pop()
                if copies > 1:
                    buf.extend(buf[start:] * (copies - 1))
            else:
                buf.append(ord(ch))
        return buf.decode("ascii")
```

## C++ 与 Java 的实现细节

左括号处保存外层前缀和重复次数，右括号处才展开当前片段。设编码长度为 n，展开后长 L，嵌套深度为 d，各层实际写入的字符总数为 W。时间 O(n+W)，W 包含同一片段在不同层的重复写入。包含输出缓冲区的空间 O(L+d)。

### C++ · 基础解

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

## C++ · 把重复段直接追加到结果缓冲区

每个左括号只保存当前输出长度和重复次数。遇到右括号时，原来的子串已经在结果缓冲区中，直接把这段再复制若干次即可，不会逐层搬运外侧前缀。设编码长 n、解码长 L，时间 O(n+L)，保存输出和栈共需 O(n+L) 空间。

### C++ · 对照解

```cpp
class Solution {
public:
    string decodeString(string s) {
        string out;
        vector<pair<size_t, int>> stack;
        int k = 0;
        for (char c : s) {
            if (c >= '0' && c <= '9')
                k = k * 10 + c - '0';
            else if (c == '[') {
                stack.emplace_back(out.size(), k);
                k = 0;
            } else if (c == ']') {
                auto [start, count] = stack.back();
                stack.pop_back();
                size_t size = out.size() - start;
                while (--count > 0)
                    out.append(out, start, size);
            } else
                out.push_back(c);
        }
        return out;
    }
};
```

## C++ · 先算展开长度，再成倍复制已经写好的片段

第一遍只统计长度。每层记录进入括号前的长度和重复次数，出括号时把这一段展开后的长度合并回上一层。第二遍按确切长度一次分配输出，在右括号处用已完成的前缀填满剩余副本，每轮最多复制已经写好的长度，读写区间不相交。内层已写的第一份保留在原位，外层不用搬移它。设编码长度为 n，展开长度为 L，最大嵌套深度为 d。时间 O(n+L)，除输出外的辅助空间 O(d)。

### C++ · 第三解

```cpp
class Solution {
    size_t expandedSize(const string& s) {
        vector<pair<size_t, int>> levels;
        size_t length = 0;
        int repeat = 0;
        for (char c : s) {
            if (c >= '0' && c <= '9')
                repeat = repeat * 10 + c - '0';
            else if (c == '[') {
                levels.emplace_back(length, repeat);
                repeat = 0;
                length = 0;
            } else if (c == ']') {
                auto t = levels.back();
                levels.pop_back();
                length = t.first + t.second * length;
            } else
                ++length;
        }
        return length;
    }

public:
    string decodeString(string s) {
        string result(expandedSize(s), char(0));
        vector<pair<size_t, int>> levels;
        size_t pos = 0;
        int repeat = 0;
        for (char c : s) {
            if (c >= '0' && c <= '9')
                repeat = repeat * 10 + c - '0';
            else if (c == '[') {
                levels.emplace_back(pos, repeat);
                repeat = 0;
            } else if (c == ']') {
                auto [start, k] = levels.back();
                levels.pop_back();
                size_t end = start + (pos - start) * k;
                while (pos < end) {
                    size_t width = min(pos - start, end - pos);
                    copy_n(result.data() + start, width, result.data() + pos);
                    pos += width;
                }
            } else
                result[pos++] = c;
        }
        return result;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 把重复段直接追加到结果缓冲区

每个左括号只保存当前输出长度和重复次数。遇到右括号时，原来的子串已经在结果缓冲区中，直接把这段再复制若干次即可，不会逐层搬运外侧前缀。设编码长 n、解码长 L，时间 O(n+L)，保存输出和栈共需 O(n+L) 空间。

### Java · 对照解

```java
class Solution {
    public String decodeString(String s) {
        StringBuilder out = new StringBuilder();
        int[] starts = new int[s.length()], repeats = new int[s.length()];
        int top = 0, k = 0;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c >= '0' && c <= '9')
                k = k * 10 + c - '0';
            else if (c == '[') {
                starts[top] = out.length();
                repeats[top++] = k;
                k = 0;
            } else if (c == ']') {
                int start = starts[--top], end = out.length();
                for (int t = 1; t < repeats[top]; t++)
                    out.append(out, start, end);
            } else
                out.append(c);
        }
        return out.toString();
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、C++ · 第三解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 2,718 组输入用于[专项测试](../check_small.py)。在 Hot 100 目录运行 `python3 -B check_small.py --only 394` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
