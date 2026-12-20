# 125. 验证回文串

简单 · 算法 · [原题](https://leetcode.cn/problems/valid-palindrome/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../124/README.md) · [下一题](../126/README.md)

忽略非字母数字和大小写，判断字符串是否为回文。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/valid-palindrome/submissions/764037478/) | 494/494 | 11 ms | 43.11% | 19.3 MB | 88.78% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/valid-palindrome/submissions/764041610/) | 494/494 | 1 ms | 99.62% | 19.2 MB | 97.61% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 跳过非字母数字，双向比较

左右指针各自跳过不参与比较的字符。遇到两个有效字符时按小写形式比较，再一起向内移动。

### 为什么成立

每次比较的正是过滤后字符串尚未匹配的两端。任意一次不等都否定了回文条件。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

空字符串或仅有标点的字符串会自然返回真。输入限定为 ASCII，不需要额外的 Unicode 归一化。

### Python 3 · 基础解

```python
class Solution:
    def isPalindrome(self, s):
        i, j = 0, len(s) - 1
        while i < j:
            a, b = s[i], s[j]
            if not a.isalnum():
                i += 1
            elif not b.isalnum():
                j -= 1
            elif a.lower() != b.lower():
                return False
            else:
                i += 1
                j -= 1
        return True
```

## 一次删除 ASCII 标点与空白

按可打印 ASCII 的限制，用字符转换表删除标点和空白。将剩余字符统一转为小写，和逆序副本比较。

可打印 ASCII 中去掉标点与空格后，余下的恰好是英文字母和数字。清洗后的字符串等于其逆序串正是回文条件。

时间为 O(n)，辅助空间为 O(n)。只有符号时得到空串，结果为真。额外存储清洗和反转结果，仅适用于题设字符集。

### Python 3 · 对照解

```python
from string import punctuation, whitespace


class Solution:
    def isPalindrome(self, s):
        clean = s.translate(str.maketrans("", "", punctuation + whitespace)).lower()
        return clean == clean[::-1]
```

## C++ 与 Java 的实现细节

双指针从两端略过非字母数字字符，比较时统一小写。只检查参与回文判定的位置，时间 O(n)，辅助空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool isPalindrome(string s) {
        int l = 0, r = int(s.size()) - 1;
        while (l < r) {
            while (l < r && !isalnum((unsigned char)s[l])) l++;
            while (l < r && !isalnum((unsigned char)s[r])) r--;
            if (tolower((unsigned char)s[l++]) != tolower((unsigned char)s[r--])) return false;
        }
        return true;
    }
};
```

### Java

```java
class Solution {
    public boolean isPalindrome(String s) {
        int l = 0, r = s.length() - 1;
        while (l < r) {
            while (l < r && !Character.isLetterOrDigit(s.charAt(l))) l++;
            while (l < r && !Character.isLetterOrDigit(s.charAt(r))) r--;
            if (Character.toLowerCase(s.charAt(l++)) != Character.toLowerCase(s.charAt(r--)))
                return false;
        }
        return true;
    }
}
```

## 本地复核

基础解 通过 3 + 100 组、对照解 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
