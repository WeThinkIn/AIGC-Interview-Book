# 451. 根据字符出现频率排序

中等 · 算法 · [原题](https://leetcode.cn/problems/sort-characters-by-frequency/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../450/README.md) · [下一题](../452/README.md)

重排字符串，使出现次数多的字符排在前面，每种字符连续出现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/sort-characters-by-frequency/submissions/764050091/) | 33/33 | 5 ms | 90.93% | 20.1 MB | 43.91% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 先统计字符频率，再按频率整段拼接

先用计数表统计每个字符的次数，再对不同字符按次数降序排列，按次数重复各字符并一次拼接。

### 为什么成立

每个字符只形成一个长度等于其次数的连续块，块长非递增且字符总数保持不变。σ 是不同字符数。

时间复杂度为 `O(n+σ log σ)`，辅助空间为 `O(n) 含拼接缓冲`。

### 边界条件

次数相同的字符块可以交换位置，但同一种字符仍应聚在一起。大小写字母需要分别统计。

### Python 3

```python
from collections import Counter


class Solution:
    def frequencySort(self, s):
        return "".join(ch * freq for ch, freq in Counter(s).most_common())
```

## C++ 与 Java 的实现细节

先计数，再只排序出现过的字符。每个字符按频次连续写出，频次相同的顺序可以任意。字母数字集合固定，时间 O(n)，不计输出的计数空间 O(1)。

### C++

```cpp
class Solution {
public:
    string frequencySort(string s) {
        int f[128] = {};
        string chars;
        for (char c : s)
            if (++f[c] == 1) chars += c;
        sort(chars.begin(), chars.end(), [&](char a, char b) { return f[a] > f[b]; });
        string ans;
        ans.reserve(s.size());
        for (char c : chars)
            ans.append(f[c], c);
        return ans;
    }
};
```

### Java

```java
class Solution {
    public String frequencySort(String s) {
        int[] f = new int[128];
        List<Character> chars = new ArrayList<>();
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (++f[c] == 1) chars.add(c);
        }
        chars.sort((a, b) -> Integer.compare(f[b], f[a]));
        StringBuilder ans = new StringBuilder(s.length());
        for (char c : chars)
            for (int j = 0; j < f[c]; j++)
                ans.append(c);
        return ans.toString();
    }
}
```

## 本地复核

Python 3 通过 3 + 46 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
