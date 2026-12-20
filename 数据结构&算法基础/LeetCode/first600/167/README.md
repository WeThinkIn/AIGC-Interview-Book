# 167. 两数之和 II - 输入有序数组

中等 · 算法 · [原题](https://leetcode.cn/problems/two-sum-ii-input-array-is-sorted/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../166/README.md) · [下一题](../168/README.md)

在非递减数组中找到两个不同位置，它们的数值和等于目标。返回从一开始的两个下标。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/two-sum-ii-input-array-is-sorted/submissions/764038849/) | 26/26 | 9 ms | 31.51% | 22.4 MB | 6.87% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/two-sum-ii-input-array-is-sorted/submissions/764041859/) | 26/26 | 0 ms | 100.00% | 22.4 MB | 5.49% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 利用升序条件从两端排除下标

将最小值与最大值相加。和偏小时移动左端，偏大时移动右端，命中目标时直接返回。

### 为什么成立

和偏小意味着左端与其他任何数配对都达不到目标，同理，和偏大时右端不可能参与可行答案。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

双指针在数组内采用零基下标，两端命中后都要加一。相同的值也必须来自两个不同位置。

### Python 3 · 基础解

```python
class Solution:
    def twoSum(self, numbers, target):
        i, j = 0, len(numbers) - 1
        while i < j:
            total = numbers[i] + numbers[j]
            if total == target:
                return [i + 1, j + 1]
            if total < target:
                i += 1
            else:
                j -= 1
        return []
```

## 二分跳过整段无效端点

和太大时，二分找到不超过当前左端所需补数的最右位置。和太小时，对左端做对称处理。

被右端跳过的数连最小的左值都无法相配，更大的左值同样无解。左端跳过的数即使配上右端最大值仍偏小，因此解始终留在区间里。

时间为 O(n log n) 最坏，单次跳跃 O(log n)，辅助空间为 O(1)。使用半开区间保证每轮至少排除一项。跨度很小时重复二分可能不如线性双指针。

### Python 3 · 对照解

```python
from bisect import bisect_left, bisect_right


class Solution:
    def twoSum(self, numbers, target):
        i, j = 0, len(numbers) - 1
        while i < j:
            gap = target - numbers[i]
            if gap == numbers[j]:
                return [i + 1, j + 1]
            if gap < numbers[j]:
                j = bisect_right(numbers, gap, i + 1, j) - 1
            else:
                i = bisect_left(numbers, target - numbers[j], i + 1, j)
        return []
```

## C++ 与 Java 的实现细节

利用有序性，和偏小时当前最小值没有搭档，和偏大时最大值没有搭档。两端向内移动，输出下标加一。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<int> twoSum(vector<int>& numbers, int target) {
        int i = 0, j = numbers.size() - 1;
        while (i < j) {
            int s = numbers[i] + numbers[j];
            if (s < target)
                i++;
            else if (s > target)
                j--;
            else
                return {i + 1, j + 1};
        }
        return {};
    }
};
```

### Java

```java
class Solution {
    public int[] twoSum(int[] numbers, int target) {
        int i = 0, j = numbers.length - 1;
        while (i < j) {
            int s = numbers[i] + numbers[j];
            if (s < target)
                i++;
            else if (s > target)
                j--;
            else
                return new int[] {i + 1, j + 1};
        }
        return new int[] {};
    }
}
```

## 本地复核

基础解 通过 3 + 95 组、对照解 通过 3 + 95 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
