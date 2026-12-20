# 350. 两个数组的交集 II

简单 · 算法 · [原题](https://leetcode.cn/problems/intersection-of-two-arrays-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../349/README.md) · [下一题](../351/README.md)

计算两个整数数组的多重集交集，重复元素要按较少的出现次数保留。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/intersection-of-two-arrays-ii/submissions/764045571/) | 61/61 | 0 ms | 100.00% | 19.1 MB | 85.50% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用较短数组记录每个数剩余的匹配次数

统计较短数组的频次，按顺序扫描另一数组。只要当前数字在频次表中还有余量，就输出一次并消耗一个名额。

### 为什么成立

同一个值在扫描端有多少次机会、在计数端有多少个名额，实际配对数就等于二者中的较小值。不同值之间互不影响。

时间复杂度为 `期望 O(m+n)`，辅助空间为 `O(min(m,n))`。

### 边界条件

频次归零后不能继续添加该数。题目不要求结果排序，无需付出排序开销。

### Python 3

```python
from collections import Counter


class Solution:
    def intersect(self, nums1, nums2):
        if len(nums1) > len(nums2):
            nums1, nums2 = nums2, nums1
        remaining = Counter(nums1)
        out = []
        for v in nums2:
            if remaining[v]:
                out.append(v)
                remaining[v] -= 1
        return out
```

## C++ 与 Java 的实现细节

使用 0 到 1000 的直接寻址频次表。扫描第二组时每成功配对就扣一次库存，重复次数自然取两组的较小值。时间 O(m+n)，计数表大小固定。Java 借用第二组开头暂存结果。

### C++

```cpp
class Solution {
public:
    vector<int> intersect(vector<int>& nums1, vector<int>& nums2) {
        int count[1001] = {};
        for (int x : nums1)
            count[x]++;
        vector<int> ans;
        for (int x : nums2)
            if (count[x] > 0) {
                count[x]--;
                ans.push_back(x);
            }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int[] intersect(int[] nums1, int[] nums2) {
        int[] count = new int[1001];
        for (int x : nums1)
            count[x]++;
        int k = 0;
        for (int x : nums2)
            if (count[x] > 0) {
                count[x]--;
                nums2[k++] = x;
            }
        return Arrays.copyOf(nums2, k);
    }
}
```

## 本地复核

Python 3 通过 2 + 64 组、C++ 通过 2 + 11 组、Java 通过 2 + 11 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
