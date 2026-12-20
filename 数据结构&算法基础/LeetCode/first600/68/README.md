# 68. 文本左右对齐

困难 · 算法 · [原题](https://leetcode.cn/problems/text-justification/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../67/README.md) · [下一题](../69/README.md)

每行贪心放入尽量多的单词，普通行两端对齐，最后一行左对齐。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/text-justification/submissions/764035267/) | 30/30 | 0 ms | 100.00% | 19.2 MB | 47.21% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 先确定每行单词数，再均分空格

累加单词字母数，加入下一个词时同时为每个间隙预留一格。行内单词确定后，将剩余空格按间隙数整除，余下的空格依次分给左侧间隙。

### 为什么成立

若再放一个单词会超过行宽，当前分行恰好满足尽量多放的要求。整除和取余让间距最多差一格，且较宽间距全部位于左边。

时间复杂度为 `O(L)，L 为输出总字符数`，辅助空间为 `O(W)，W 为行宽`。

### 边界条件

只有一个单词的非末行没有可分配的间隙，要在末尾补空格。最后一行的词间固定一个空格。

### Python 3

```python
class Solution:
    def fullJustify(self, words: list[str], maxWidth: int) -> list[str]:
        lines = []
        i = 0
        while i < len(words):
            letters = len(words[i])
            j = i + 1
            while j < len(words) and letters + j - i + len(words[j]) <= maxWidth:
                letters += len(words[j])
                j += 1
            gaps = j - i - 1
            if not gaps or j == len(words):
                line = " ".join(words[i:j]).ljust(maxWidth)
            else:
                width, extra = divmod(maxWidth - letters, gaps)
                parts = [words[i]]
                for gap in range(gaps):
                    parts.append(" " * (width + (gap < extra)))
                    parts.append(words[i + gap + 1])
                line = "".join(parts)
            lines.append(line)
            i = j
        return lines
```

## C++ 与 Java 的实现细节

先用最少一个间隔贪心确定每行能放下的词，再平均分配空格，把余数交给左侧间隔。末行和单词独占一行时在行尾补齐。时间与输出长度成正比，额外缓冲 O(行宽)。

### C++

```cpp
class Solution {
public:
    vector<string> fullJustify(vector<string>& words, int maxWidth) {
        vector<string> out;
        for (int i = 0; i < words.size();) {
            int end = i, sum = 0;
            while (end < words.size() && sum + (end - i) + words[end].size() <= maxWidth)
                sum += words[end++].size();
            int gaps = end - i - 1, spaces = maxWidth - sum;
            bool last = end == words.size();
            string line = words[i];
            for (int j = 0; j < gaps; j++) {
                int cnt = last ? 1 : spaces / gaps + (j < spaces % gaps);
                line.append(cnt, ' ');
                line += words[i + 1 + j];
            }
            line.append(maxWidth - line.size(), ' ');
            out.push_back(move(line));
            i = end;
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<String> fullJustify(String[] words, int maxWidth) {
        List<String> out = new ArrayList<>();
        for (int i = 0; i < words.length;) {
            int end = i, sum = 0;
            while (end < words.length && sum + end - i + words[end].length() <= maxWidth)
                sum += words[end++].length();
            int gaps = end - i - 1, spaces = maxWidth - sum;
            boolean last = end == words.length;
            StringBuilder line = new StringBuilder(maxWidth);
            line.append(words[i]);
            for (int j = 0; j < gaps; j++) {
                int n = last ? 1 : spaces / gaps + (j < spaces % gaps ? 1 : 0);
                line.append(" ".repeat(n)).append(words[i + j + 1]);
            }
            line.append(" ".repeat(maxWidth - line.length()));
            out.add(line.toString());
            i = end;
        }
        return out;
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
