# 389. 找不同

简单 · 算法 · [原题](https://leetcode.cn/problems/find-the-difference/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../388/README.md) · [下一题](../390/README.md)

第二个字符串由第一个串随机打乱并加入一个字母形成，找出该字母。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/find-the-difference/submissions/764047156/) | 54/54 | 0 ms | 100.00% | 19 MB | 86.48% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用字符编码总和消去重排部分

将各字符转换为整数编码，分别求和后相减，再把差值转回字符。

### 为什么成立

重新排列不改变编码总和。原有的每一份字符都会抵消，差值正好是唯一新增字符的编码。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

新增字符可能在原串中已出现多次。只比较字符集合无法识别这种情况。

### Python 3

```python
class Solution:
    def findTheDifference(self, s, t):
        return chr(sum(map(ord, t)) - sum(map(ord, s)))
```

## C++ 与 Java 的实现细节

把两个字符串的字符编码全部异或。相同字符出现的偶数份抵消，只剩新增的一份。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    char findTheDifference(string s, string t) {
        char ans = 0;
        for (char c : s)
            ans ^= c;
        for (char c : t)
            ans ^= c;
        return ans;
    }
};
```

### Java

```java
class Solution {
    public char findTheDifference(String s, String t) {
        char ans = t.charAt(s.length());
        for (int i = 0; i < s.length(); i++)
            ans ^= s.charAt(i) ^ t.charAt(i);
        return ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
