# 418. 屏幕可显示句子的数量

中等 · 算法 · [原题](https://leetcode.cn/problems/sentence-screen-fitting/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../417/README.md) · [下一题](../419/README.md)

在指定行列的屏幕上连续排入循环句子，单词不能拆开，求可完整显示多少遍。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0400-0499/0418.Sentence%20Screen%20Fitting/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 在循环句子中缓存每个行首的推进距离

用空格连接单词并在末尾追加空格，视为循环文本。每行先尝试跳过列数个字符，再退回完整单词边界或跳过行末空格，缓存该起点的推进量。

### 为什么成立

每行放下的最长完整前缀不会使后续能显示的内容变少。下一行起点始终位于单词开头，总推进量除以循环长度就是完成的句数。

时间复杂度为 `O(L+rows+u·w)，L 为句长，u 为出现过的行首数，w 为最长词长`，辅助空间为 `O(L)`。

### 边界条件

单个单词比一行还长时，该起点无法推进。正好放完一词时行尾空格可以省略。

### Python 3

```python
class Solution:
    def wordsTyping(self, sentence, rows, cols):
        s = " ".join(sentence) + " "
        n = len(s)
        steps = {}
        p = 0
        for _ in range(rows):
            start = p % n
            if start not in steps:
                j = start + cols
                if s[j % n] == " ":
                    j += 1
                else:
                    while j > start and s[(j - 1) % n] != " ":
                        j -= 1
                steps[start] = j - start
            p += steps[start]
        return p // n
```

## C++ 与 Java 的实现细节

把句子连接成末尾含一个空格的周期串，预先计算每个位置向前退到词首或越过空格的修正量。每行只需一次跳转，末尾累计下标除以周期长度就是完整句数。句子字符数为 L 时，时间 O(L+行数)，空间 O(L)。

### C++

```cpp
class Solution {
public:
    int wordsTyping(vector<string>& sentence, int rows, int cols) {
        string s;
        for (auto& word : sentence) {
            s += word;
            s += ' ';
        }
        int len = s.size();
        vector<int> offset(len);
        for (int i = 0; i < len; i++)
            if (s[i] == ' ')
                offset[i] = 1;
            else if (i > 0)
                offset[i] = offset[i - 1] - 1;
        long long p = 0;
        while (rows-- > 0) {
            p += cols;
            p += offset[p % len];
        }
        return p / len;
    }
};
```

### Java

```java
class Solution {
    public int wordsTyping(String[] sentence, int rows, int cols) {
        String s = String.join(" ", sentence) + " ";
        int len = s.length();
        int[] offset = new int[len];
        for (int i = 0; i < len; i++)
            if (s.charAt(i) == ' ')
                offset[i] = 1;
            else if (i > 0)
                offset[i] = offset[i - 1] - 1;
        long p = 0;
        while (rows-- > 0) {
            p += cols;
            p += offset[(int) (p % len)];
        }
        return (int) (p / len);
    }
}
```

## 本地复核

Python 3 通过 300 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
