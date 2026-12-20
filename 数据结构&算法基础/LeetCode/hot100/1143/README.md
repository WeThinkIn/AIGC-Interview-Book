# 1143. 最长公共子序列

Hot 100 · 第 94 题 · 多维动态规划

中等 · 算法 · [原题](https://leetcode.cn/problems/longest-common-subsequence/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../5/README.md) · [下一题](../72/README.md)

求两个字符串的最长公共子序列长度。

**数据范围与要求**　两个字符串分别含 1 到 1,000 个小写英文字母。选出的字符只需保持先后次序，可以不连续。没有公共字符时长度为 0。

Python 3 本次推荐[基础解](main.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[对照解](Alternative.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/longest-common-subsequence/submissions/764031004/) | 51/51 | 2 ms | 99.98% | 19 MB | 98.69% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/longest-common-subsequence/submissions/764236907/) | 51/51 | 221 ms | 99.40% | 19 MB | 98.09% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/longest-common-subsequence/submissions/764186591/) | 51/51 | 14 ms | 97.44% | 9 MB | 96.96% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/longest-common-subsequence/submissions/764236924/) | 51/51 | 1 ms | 99.97% | 8.8 MB | 99.62% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/longest-common-subsequence/submissions/764186641/) | 51/51 | 8 ms | 98.86% | 42.2 MB | 94.98% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/longest-common-subsequence/submissions/764236944/) | 51/51 | 4 ms | 100.00% | 42 MB | 98.70% |

</div>

## 用位集合保存 LCS 行的增量

把较短串的每个字符出现位置预先编码为位集合。动态规划某一行沿列方向只可能保持不变或加一，用 bits 的置位位置记录首次达到每个长度的列。加入一个新字符时，把它的所有匹配位置与旧 bits 合并。

### 手推一例

输入为 `text1 = "abcde"`，`text2 = "ace"`。

输出 `3`。

a、c、e 在两个字符串中都按相同顺序出现，允许跳过 b 和 d。较短串本身已经完整匹配，所以长度 3 既可达到，也不可能再增大。

### 为什么成立

将旧 bits 左移一位并补上最低位，给出了每个长度可以尝试的新起点。二进制减法从每个起点向更高位借位，直到遇到第一个可用候选，combined 与差值取反后的交集就保留各段第一个候选。它们恰好是新一行各长度最早达到的位置，置位总数即答案。m 为短串长，n 为长串长，d 为短串不同字符数。

时间复杂度为 `O((m+n)·⌈m/w⌉) 字操作`，辅助空间为 `O(d·⌈m/w⌉) 个机器字`。

### 边界条件

手推 abcde 和 ace 时，最终置位对应 a、c、e 三个位置。按 w 位的底层整数块计算开销，Python 大整数按位操作随短串长度增长。

### 如何选解法

若仅求长度，滚动数组把存储降到较短字符串的长度。另一种写法把相邻两列的增量编码成位，整组更新。串长超过一个机器字时，左移的进位和减法的借位都要跨字传递。若要还原公共子序列，保留完整状态表更直观。

### Python 3 · 基础解

```python
class Solution:
    def longestCommonSubsequence(self, text1, text2):
        if len(text1) > len(text2):
            text1, text2 = text2, text1
        positions = {}
        for i, ch in enumerate(text1):
            positions[ch] = positions.get(ch, 0) | (1 << i)
        # bits 中第 i 位记录当前 DP 行从第 i 列到下一列是否增加 1。
        bits = 0
        for ch in text2:
            combined = positions.get(ch, 0) | bits
            shifted = (bits << 1) | 1
            bits = combined & ~(combined - shifted)
        return bits.bit_count()
```

## Python 3 · 只保存一行动态规划值

每一列维护当前两个前缀的最长公共子序列长度。字符相同就从左上角延长一位，不同就取左方和上方的较大值。改写前保留本列旧值，作为下一列的左上角。时间 O(mn)，辅助空间 O(min(m,n))，适合核对位集版本的每一步。

### Python 3 · 对照解

```python
class Solution:
    def longestCommonSubsequence(self, text1, text2):
        if len(text1) < len(text2):
            text1, text2 = text2, text1
        row = [0] * (len(text2) + 1)
        for x in text1:
            prev = 0
            for j, y in enumerate(text2, 1):
                above = row[j]
                if x == y:
                    row[j] = prev + 1
                elif row[j - 1] > above:
                    row[j] = row[j - 1]
                prev = above
        return row[-1]
```

## C++ 与 Java 的实现细节

C++ 和 Java 把较短字符串放在列方向，用一行数组保存动态规划状态。改写当前列之前，用一个变量保留左上角的旧值。字符相同就把左上角加一，不同时在上方与左侧中取较大值。时间 O(mn)，辅助空间 O(min(m,n))。这种写法方便核对 Python 位并行解法中的每一行。

### C++ · 基础解

```cpp
class Solution {
public:
    int longestCommonSubsequence(string text1, string text2) {
        if (text1.size() < text2.size()) swap(text1, text2);
        vector<int> row(text2.size() + 1);
        for (char c : text1) {
            int diagonal = 0;
            for (int j = 1; j <= text2.size(); j++) {
                int above = row[j];
                if (c == text2[j - 1])
                    row[j] = diagonal + 1;
                else if (row[j - 1] > above)
                    row[j] = row[j - 1];
                diagonal = above;
            }
        }
        return row.back();
    }
};
```

## C++ · 用 64 位字并行计算动态规划增量

以 64 位字数组保存每行动态规划相邻两列的增量位。候选位由上一行的增量和当前字符的匹配位取并集，减去左移后的增量及首位的 1，使每个区间内最靠左的候选得到保留。逐字传递移位进位和无符号减法借位，最后统计置位数。设短串长度为 n、长串长度为 m，固定小写字母表下时间 O(m⌈n/64⌉+n)，额外空间 O(26⌈n/64⌉)。

### C++ · 对照解

```cpp
class Solution {
public:
    int longestCommonSubsequence(string text1, string text2) {
        if (text1.size() < text2.size()) swap(text1, text2);
        using Word = unsigned long long;
        int size = (text2.size() + 63) / 64;
        vector<vector<Word>> match(26, vector<Word>(size));
        vector<Word> row(size);
        for (int i = 0; i < text2.size(); i++)
            match[text2[i] - 'a'][i >> 6] |= Word(1) << (i & 63);
        for (char c : text1) {
            const auto& indices = match[c - 'a'];
            Word carry = 1, borrow = 0;
            for (int j = 0; j < size; j++) {
                Word prev = row[j], x = prev | indices[j], y = (prev << 1) | carry;
                carry = prev >> 63;
                Word delta = x - y;
                row[j] = x & ~(delta - borrow);
                borrow = (x < y) || (delta < borrow);
            }
        }
        int answer = 0;
        for (Word x : row)
            answer += __builtin_popcountll(x);
        return answer;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int longestCommonSubsequence(String text1, String text2) {
        if (text1.length() < text2.length()) {
            String temp = text1;
            text1 = text2;
            text2 = temp;
        }
        char[] pattern = text2.toCharArray();
        int[] row = new int[pattern.length + 1];
        for (int i = 0; i < text1.length(); ++i) {
            char c = text1.charAt(i);
            int diagonal = 0;
            for (int j = 1; j <= pattern.length; ++j) {
                int above = row[j];
                if (c == pattern[j - 1])
                    row[j] = diagonal + 1;
                else if (row[j - 1] > above)
                    row[j] = row[j - 1];
                diagonal = above;
            }
        }
        return row[pattern.length];
    }
}
```

## Java · 跨 long 字传递移位进位和减法借位

以 64 位字数组保存每行动态规划相邻两列的增量位。候选位由上一行的增量和当前字符的匹配位取并集，减去左移后的增量及首位的 1，使每个区间内最靠左的候选得到保留。逐字传递移位进位和无符号减法借位，最后统计置位数。设短串长度为 n、长串长度为 m，固定小写字母表下时间 O(m⌈n/64⌉+n)，额外空间 O(26⌈n/64⌉)。

### Java · 对照解

```java
class Solution {
    public int longestCommonSubsequence(String text1, String text2) {
        if (text1.length() < text2.length()) {
            String temp = text1;
            text1 = text2;
            text2 = temp;
        }
        int size = (text2.length() + 63) >>> 6;
        long[][] positions = new long[26][size];
        long[] row = new long[size];
        for (int i = 0; i < text2.length(); ++i)
            positions[text2.charAt(i) - 'a'][i >>> 6] |= 1L << (i & 63);
        for (int i = 0; i < text1.length(); ++i) {
            long[] pos = positions[text1.charAt(i) - 'a'];
            long carry = 1, borrow = 0;
            for (int j = 0; j < size; ++j) {
                long before = row[j], x = before | pos[j], y = before << 1 | carry;
                carry = before >>> 63;
                long delta = x - y;
                row[j] = x & ~(delta - borrow);
                borrow = (Long.compareUnsigned(x, y) < 0 || delta == 0 && borrow != 0) ? 1 : 0;
            }
        }
        int answer = 0;
        for (long x : row)
            answer += Long.bitCount(x);
        return answer;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 3,844 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 1143` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
