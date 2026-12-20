# 383. 赎金信

简单 · 算法 · [原题](https://leetcode.cn/problems/ransom-note/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../382/README.md) · [下一题](../384/README.md)

判断杂志中的字母是否足以拼出目标字符串，每个位置只能使用一次。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/ransom-note/submissions/764046782/) | 131/131 | 1 ms | 99.10% | 19.2 MB | 98.12% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 逐种核对二十六个小写字母的余量

枚举目标中出现过的字母，使用字符串的计数操作分别取得需求和供给，任一字母不足即可结束。

### 为什么成立

各字母只能满足同种需求，且不同字母间不争用位置。每种需求都不超过供给，等价于存在完整拼法。

时间复杂度为 `O(Σ(m+n))，题设 Σ 至多为 26`，辅助空间为 `O(Σ)`。

### 边界条件

同一字母可能需要多个副本。若字符种类不再有固定上界，可以改为一次扫描统计频数。

### Python 3

```python
class Solution:
    def canConstruct(self, ransomNote, magazine):
        return all(ransomNote.count(c) <= magazine.count(c) for c in set(ransomNote))
```

## C++ 与 Java 的实现细节

按小写字母统计可用次数，再逐个扣除需求。长度不足或任一计数变负就能提前结束。时间 O(m+n)，固定字母表下空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool canConstruct(string ransomNote, string magazine) {
        if (ransomNote.size() > magazine.size()) return false;
        int cnt[26] = {};
        for (char c : magazine)
            cnt[c - 'a']++;
        for (char c : ransomNote)
            if (--cnt[c - 'a'] < 0) return false;
        return true;
    }
};
```

### Java

```java
class Solution {
    public boolean canConstruct(String ransomNote, String magazine) {
        if (ransomNote.length() > magazine.length()) return false;
        int[] cnt = new int[26];
        for (int i = 0; i < magazine.length(); i++)
            cnt[magazine.charAt(i) - 'a']++;
        for (int i = 0; i < ransomNote.length(); i++)
            if (--cnt[ransomNote.charAt(i) - 'a'] < 0) return false;
        return true;
    }
}
```

## 本地复核

Python 3 通过 3 + 75 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
