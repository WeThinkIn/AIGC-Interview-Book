# 448. 找到所有数组中消失的数字

简单 · 算法 · [原题](https://leetcode.cn/problems/find-all-numbers-disappeared-in-an-array/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../447/README.md) · [下一题](../449/README.md)

长度为 n 的数组中每个数都在一到 n 内，找出从未出现的数。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/find-all-numbers-disappeared-in-an-array/submissions/764049897/) | 35/35 | 41 ms | 43.08% | 30.6 MB | 37.29% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/find-all-numbers-disappeared-in-an-array/submissions/764160399/) | 35/35 | 19 ms | 96.85% | 30.3 MB | 76.03% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 以负号标记出现过的整数

把值 v 映射到第 v−1 个下标，将那里改为负数。第二次扫描所有仍为正数的位置，输出对应值。

### 为什么成立

位置 i 变为负数当且仅当曾经遇到过值 i+1。重复遇到同一值也不会撤销标记，因此保留正号的位置正好对应缺失值。

时间复杂度为 `O(n)`，辅助空间为 `O(1)，不计输出`。

### 边界条件

扫描时使用绝对值获取原数字。输入的符号会被改写。

### Python 3 · 基础解

```python
class Solution:
    def findDisappearedNumbers(self, nums):
        for x in nums:
            j = abs(x) - 1
            if nums[j] > 0:
                nums[j] = -nums[j]
        return [i + 1 for i, x in enumerate(nums) if x > 0]
```

## 字节数组直接标记出现过的正数

开一个按数值寻址的字节数组，读到一个数就将其对应位置标成一，最后收集没有被标记的正下标。

题目规定所有数都在一到 n 之间，每个可能的值有唯一标记。重复写一不改变是否出现的结论。

时间为 O(n)，辅助空间为 O(n)。保留原输入，代价是额外的标记空间。若要满足进阶的原地要求，选用主版。

### Python 3 · 对照解

```python
class Solution:
    def findDisappearedNumbers(self, nums):
        seen = bytearray(len(nums) + 1)
        for x in nums:
            seen[x] = 1
        return [x for x in range(1, len(seen)) if not seen[x]]
```

## C++ 与 Java 的实现细节

把出现过的值 x 对应到下标 x−1 并设为负。重复出现时保持负号。收集正数所在下标后恢复符号。时间 O(n)，除输出外空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<int> findDisappearedNumbers(vector<int>& nums) {
        for (int x : nums) {
            int i = abs(x) - 1;
            nums[i] = -abs(nums[i]);
        }
        vector<int> ans;
        for (int i = 0; i < nums.size(); i++) {
            if (nums[i] > 0)
                ans.push_back(i + 1);
            else
                nums[i] = -nums[i];
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public List<Integer> findDisappearedNumbers(int[] nums) {
        for (int x : nums) {
            int i = Math.abs(x) - 1;
            nums[i] = -Math.abs(nums[i]);
        }
        List<Integer> ans = new ArrayList<>();
        for (int i = 0; i < nums.length; i++) {
            if (nums[i] > 0)
                ans.add(i + 1);
            else
                nums[i] = -nums[i];
        }
        return ans;
    }
}
```

## 本地复核

基础解 通过 2 + 65 组、对照解 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
