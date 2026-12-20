# 567. 字符串的排列

中等 · 算法 · [原题](https://leetcode.cn/problems/permutation-in-string/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../566/README.md) · [下一题](../568/README.md)

判断第二个字符串里是否有一段连续子串恰好是第一个字符串的排列。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/permutation-in-string/submissions/764148217/) | 111/111 | 13 ms | 92.50% | 18.9 MB | 99.62% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 定长窗口只跟踪仍缺的字符总数

以第一个串的字符频次初始化缺口。右端字符进入窗口时，若原本短缺就把缺口总数减一。窗口超长时移走最左字符，若因此再次短缺就把总数加一。

### 为什么成立

窗口不长于目标且没有任何字符短缺时，每个字符的数量只能与目标完全一致。因此发现缺口为零便可返回。

时间复杂度为 `O(m+n)`，辅助空间为 `O(1)`。

### 边界条件

超额字符也要把计数减到负数，移出它时才不会误判为新增短缺。题目限定小写英文字母。

### Python 3

```python
class Solution:
    def checkInclusion(self, s1, s2):
        n = len(s1)
        if n > len(s2):
            return False
        balance = [0] * 26
        for ch in s1:
            balance[ord(ch) - 97] += 1
        needed = n
        for j, ch in enumerate(s2):
            i = ord(ch) - 97
            needed -= balance[i] > 0
            balance[i] -= 1
            if j >= n:
                i = ord(s2[j - n]) - 97
                balance[i] += 1
                needed += balance[i] > 0
            if needed == 0:
                return True
        return False
```

## C++ 与 Java 的实现细节

把模式串的各字母需求写入计数表。定长窗口加入一个字符时若仍有需求就减少缺口，移出时对称恢复。缺口为零且长度相等就找到了排列。时间 O(m+n)，固定字母表空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool checkInclusion(string s1, string s2) {
        int need[26] = {}, n = s1.size(), left = n;
        for (char c : s1)
            need[c - 'a']++;
        for (int i = 0; i < s2.size(); i++) {
            if (need[s2[i] - 'a']-- > 0) left--;
            if (i >= n && ++need[s2[i - n] - 'a'] > 0) left++;
            if (!left) return true;
        }
        return false;
    }
};
```

### Java

```java
class Solution {
    public boolean checkInclusion(String s1, String s2) {
        int[] need = new int[26];
        int n = s1.length(), left = n;
        for (int i = 0; i < n; i++)
            need[s1.charAt(i) - 'a']++;
        for (int i = 0; i < s2.length(); i++) {
            if (need[s2.charAt(i) - 'a']-- > 0) left--;
            if (i >= n && ++need[s2.charAt(i - n) - 'a'] > 0) left++;
            if (left == 0) return true;
        }
        return false;
    }
}
```

## 本地复核

Python 3 通过 2 + 90 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
