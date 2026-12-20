# 187. 重复的DNA序列

中等 · 算法 · [原题](https://leetcode.cn/problems/repeated-dna-sequences/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../186/README.md) · [下一题](../188/README.md)

找出在 DNA 字符串里出现至少两次的全部长度为十的子串。

Python 3 推荐先看[基础解](main.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/repeated-dna-sequences/submissions/764039282/) | 505/505 | 772 ms | 93.03% | 32.6 MB | 83.33% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/repeated-dna-sequences/submissions/764041977/) | 505/505 | 917 ms | 74.13% | 32.8 MB | 67.91% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 固定长度窗口配合两级去重

逐个枚举起点。新片段加入已见集合，旧片段加入重复集合。窗口固定为十个字符，提取和计算哈希的代价有常数上界。

### 为什么成立

任一片段第二次出现时必已在第一个集合中，因此会进入答案。第二个集合保证出现更多次也只返回一份。

时间复杂度为 `O(n)`，辅助空间为 `O(min(n,4¹⁰))`。

### 边界条件

允许窗口重叠。长度不足十时无需单独特判。

### Python 3 · 基础解

```python
class Solution:
    def findRepeatedDnaSequences(self, s):
        seen, repeated = set(), set()
        for i in range(len(s) - 9):
            word = s[i : i + 10]
            if word in seen:
                repeated.add(word)
            else:
                seen.add(word)
        return list(repeated)
```

## 计数后筛出重复窗口

只构造长度为十的窗口，用一个频次表累计次数，最后一次性筛选。

每个起点唯一对应一个片段出现位置，统计会包括交叠窗口。表键互异，次数大于一的键正好是所有答案。

时间为 O(n) 期望，辅助空间为 O(min(n, 4¹⁰))。字符串不足十位时没有任何窗口。频次表保存了精确次数，代价是需要再遍历一次不同片段。

### Python 3 · 对照解

```python
from collections import Counter


class Solution:
    def findRepeatedDnaSequences(self, s):
        counts = Counter(s[i : i + 10] for i in range(len(s) - 9))
        return [word for word, count in counts.items() if count > 1]
```

## C++ 与 Java 的实现细节

题设四种字符的 ASCII 码右移一位后，低两位互不相同。滚动保留最近十个字符对应的二十位编码，第二次出现时输出一次。时间 O(n+2²⁰)，固定表占 2²⁰ 字节。

### C++

```cpp
class Solution {
public:
    vector<string> findRepeatedDnaSequences(string s) {
        vector<string> out;
        if (s.size() < 11) return out;
        vector<unsigned char> seen(1 << 20);
        int key = 0;
        for (int i = 0; i < s.size(); i++) {
            key = ((key << 2) | ((s[i] >> 1) & 3)) & 0xfffff;
            if (i < 9) continue;
            if (seen[key] == 1) out.push_back(s.substr(i - 9, 10));
            if (seen[key] < 2) ++seen[key];
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<String> findRepeatedDnaSequences(String s) {
        List<String> out = new ArrayList<>();
        if (s.length() < 11)
            return out;
        byte[] seen = new byte[1 << 20];
        int key = 0;
        for (int i = 0; i < s.length(); i++) {
            key = ((key << 2) | ((s.charAt(i) >> 1) & 3)) & 0xfffff;
            if (i < 9)
                continue;
            if (seen[key] == 1)
                out.add(s.substring(i - 9, i + 1));
            if (seen[key] < 2)
                seen[key]++;
        }
        return out;
    }
}
```

## 本地复核

基础解 通过 2 + 100 组、对照解 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
