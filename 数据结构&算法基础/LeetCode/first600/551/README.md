# 551. 学生出勤记录 I

简单 · 算法 · [原题](https://leetcode.cn/problems/student-attendance-record-i/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../550/README.md) · [下一题](../552/README.md)

判断学生的出勤记录是否满足奖励条件。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/student-attendance-record-i/submissions/764054593/) | 115/115 | 0 ms | 100.00% | 19.1 MB | 37.50% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 全局次数与连续片段分别检查

统计缺勤字符总数，再检查是否出现连续三个迟到字符。

### 为什么成立

一次及以下缺勤满足第一项，任意长度至少为三的连续迟到都会包含一个长度三的片段，两个条件合取即为答案。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

分散的迟到不应累计成连续迟到；分散的缺勤则需要合并统计。

### Python 3

```python
class Solution:
    def checkRecord(self, s):
        return s.count("A") < 2 and "LLL" not in s
```

## C++ 与 Java 的实现细节

维护缺勤总次数与连续迟到次数。出现非迟到记录便把连续长度清零，第二次缺勤或第三次连续迟到时提前结束。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool checkRecord(string s) {
        int absent = 0, late = 0;
        for (char c : s) {
            if (c == 'A' && ++absent >= 2) return false;
            late = c == 'L' ? late + 1 : 0;
            if (late >= 3) return false;
        }
        return true;
    }
};
```

### Java

```java
class Solution {
    public boolean checkRecord(String s) {
        int absent = 0, late = 0;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == 'A' && ++absent >= 2) return false;
            late = c == 'L' ? late + 1 : 0;
            if (late >= 3) return false;
        }
        return true;
    }
}
```

## 本地复核

Python 3 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
