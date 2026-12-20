# 力扣中国站 · 第 1–600 题

按力扣前端题号逐题收录。**487 道免费题均有中国站正式通过回执**，其余 113 道会员题已完成本地测试。每题都提供中文思路、正确性分析、复杂度、边界条件和可运行的源码。

565 道算法题均提供 Python 3、C++ 和 Java 实现。31 道数据库题同时提供 PostgreSQL 查询和 Pandas 实现，4 道 Shell 题提供 Bash 脚本。会员题保留在原题号。本次快照按每道免费题取一份主语言实现，共核对 **134,196 个官方用例**。这包括 461 道 Python 3 算法题、22 道 PostgreSQL 题和 4 道 Bash 题。表中按实现数统计，包含同一道题的其他语言和对照版本。

<div align="center">

| 语言 | 本地通过的实现 | 官网通过的实现 | 仅本地或待核对 |
| --- | --- | --- | --- |
| Python 3 | 709 | 605 | 104 |
| C++ | 565 | 68 | 497 |
| Java | 565 | 68 | 497 |
| PostgreSQL | 31 | 22 | 9 |
| Bash | 4 | 4 | 0 |
| Pandas | 31 | 22 | 9 |

</div>

## 如何选择实现

先验证正确性和题目限制。同一道题、同一语言、同一题目版本下，若某一版时间和内存击败百分比都不低于另一版，至少一项更高，则优先选它。若两项各有优势，按运行时间击败百分比决定，时间相同再比较内存。两项持平时保留并列结论。不同语言的评测环境不同，分别展示成绩。

461 道免费算法题中有 **144 道**可比较两种 Python 3 实现，116 道的默认链接指向对照解，53 道选择了运行时间击败百分比更高、内存击败百分比较低的一版。推荐版时间击败百分比的中位数为 **97.73%**，299 道达到 90%，其中 181 道达到 100%。

官网成绩只代表对应提交的实测。一次 100% 不能证明全局最优。辅助空间复杂度与运行时进程内存衡量的对象不同，题解会说明原地修改、额外缓存和递归深度。没有官网数据的题目保留空值。

## 从哪里开始

首批代表题覆盖哈希、窗口、栈、链表、层序遍历、网格、拓扑排序、递推、缓存和选择算法。建议按下列顺序比较基础解与对照解。

[1. 两数之和](1/README.md) · [3. 无重复字符的最长子串](3/README.md) · [20. 有效的括号](20/README.md) · [206. 反转链表](206/README.md) · [102. 二叉树的层序遍历](102/README.md) · [200. 岛屿数量](200/README.md) · [207. 课程表](207/README.md) · [70. 爬楼梯](70/README.md) · [146. LRU 缓存](146/README.md) · [215. 数组中的第K个最大元素](215/README.md)

[按时间与内存复盘双版本](双版比较.md) · [区间内的 96 道 Hot 100](热题.md) · [机器可读索引](index.json) · [本地复现](复现.md)

快照时间为北京时间 2026-12-17 18:02。题名进入逐题讲解，源码栏直接打开已选文件。蓝色官网成绩可回到对应提交。会员题按公开资料核对题意，付费编辑器和隐藏用例未验证。

[1–100](#range-1) · [101–200](#range-101) · [201–300](#range-201) · [301–400](#range-301) · [401–500](#range-401) · [501–600](#range-501)

<a id="range-1"></a>

## 第 1–100 题

<div align="center">

| 题目 | 难度 | 类别 | 源码 | 主语言验证 | 时间击败 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [1. 两数之和](1/README.md) | 简单 | 算法 | [Python 3](1/main.py) · [C++](1/solution.cpp) · [Java](1/Solution.java) | [官网通过](https://leetcode.cn/problems/two-sum/submissions/764025658/) | 100.00% | 55.34% |
| [2. 两数相加](2/README.md) | 中等 | 算法 | [Python 3](2/alternative.py) · [C++](2/solution.cpp) · [Java](2/Solution.java) | [官网通过](https://leetcode.cn/problems/add-two-numbers/submissions/764031810/) | 69.55% | 75.21% |
| [3. 无重复字符的最长子串](3/README.md) | 中等 | 算法 | [Python 3](3/main.py) · [C++](3/solution.cpp) · [Java](3/Solution.java) | [官网通过](https://leetcode.cn/problems/longest-substring-without-repeating-characters/submissions/764025693/) | 99.96% | 41.52% |
| [4. 寻找两个正序数组的中位数](4/README.md) | 困难 | 算法 | [Python 3](4/main.py) · [C++](4/solution.cpp) · [Java](4/Solution.java) | [官网通过](https://leetcode.cn/problems/median-of-two-sorted-arrays/submissions/764029823/) | 100.00% | 27.37% |
| [5. 最长回文子串](5/README.md) | 中等 | 算法 | [Python 3](5/main.py) · [C++](5/solution.cpp) · [Java](5/Solution.java) | [官网通过](https://leetcode.cn/problems/longest-palindromic-substring/submissions/764030956/) | 98.78% | 75.43% |
| [6. Z 字形变换](6/README.md) | 中等 | 算法 | [Python 3](6/main.py) · [C++](6/solution.cpp) · [Java](6/Solution.java) | [官网通过](https://leetcode.cn/problems/zigzag-conversion/submissions/764032956/) | 55.65% | 82.10% |
| [7. 整数反转](7/README.md) | 中等 | 算法 | [Python 3](7/main.py) · [C++](7/solution.cpp) · [Java](7/Solution.java) | [官网通过](https://leetcode.cn/problems/reverse-integer/submissions/764033011/) | 100.00% | 39.71% |
| [8. 字符串转换整数 (atoi)](8/README.md) | 中等 | 算法 | [Python 3](8/alternative.py) · [C++](8/solution.cpp) · [Java](8/Solution.java) | [官网通过](https://leetcode.cn/problems/string-to-integer-atoi/submissions/764040998/) | 56.11% | 99.81% |
| [9. 回文数](9/README.md) | 简单 | 算法 | [Python 3](9/main.py) · [C++](9/solution.cpp) · [Java](9/Solution.java) | [官网通过](https://leetcode.cn/problems/palindrome-number/submissions/764033113/) | 74.79% | 36.60% |
| [10. 正则表达式匹配](10/README.md) | 困难 | 算法 | [Python 3](10/main.py) · [C++](10/solution.cpp) · [Java](10/Solution.java) | [官网通过](https://leetcode.cn/problems/regular-expression-matching/submissions/764033176/) | 86.31% | 37.17% |
| [11. 盛最多水的容器](11/README.md) | 中等 | 算法 | [Python 3](11/main.py) · [C++](11/solution.cpp) · [Java](11/Solution.java) | [官网通过](https://leetcode.cn/problems/container-with-most-water/submissions/764027101/) | 98.66% | 83.39% |
| [12. 整数转罗马数字](12/README.md) | 中等 | 算法 | [Python 3](12/main.py) · [C++](12/solution.cpp) · [Java](12/Solution.java) | [官网通过](https://leetcode.cn/problems/integer-to-roman/submissions/764033244/) | 82.26% | 78.55% |
| [13. 罗马数字转整数](13/README.md) | 简单 | 算法 | [Python 3](13/main.py) · [C++](13/solution.cpp) · [Java](13/Solution.java) | [官网通过](https://leetcode.cn/problems/roman-to-integer/submissions/764033294/) | 72.21% | 14.07% |
| [14. 最长公共前缀](14/README.md) | 简单 | 算法 | [Python 3](14/main.py) · [C++](14/solution.cpp) · [Java](14/Solution.java) | [官网通过](https://leetcode.cn/problems/longest-common-prefix/submissions/764033353/) | 100.00% | 37.48% |
| [15. 三数之和](15/README.md) | 中等 | 算法 | [Python 3](15/alternative.py) · [C++](15/solution.cpp) · [Java](15/Solution.java) | [官网通过](https://leetcode.cn/problems/3sum/submissions/764031404/) | 99.97% | 5.01% |
| [16. 最接近的三数之和](16/README.md) | 中等 | 算法 | [Python 3](16/main.py) · [C++](16/solution.cpp) · [Java](16/Solution.java) | [官网通过](https://leetcode.cn/problems/3sum-closest/submissions/764033414/) | 89.05% | 45.96% |
| [17. 电话号码的字母组合](17/README.md) | 中等 | 算法 | [Python 3](17/main.py) · [C++](17/solution.cpp) · [Java](17/Solution.java) | [官网通过](https://leetcode.cn/problems/letter-combinations-of-a-phone-number/submissions/764029264/) | 100.00% | 20.76% |
| [18. 四数之和](18/README.md) | 中等 | 算法 | [Python 3](18/main.py) · [C++](18/solution.cpp) · [Java](18/Solution.java) | [官网通过](https://leetcode.cn/problems/4sum/submissions/764033472/) | 99.72% | 41.69% |
| [19. 删除链表的倒数第 N 个结点](19/README.md) | 中等 | 算法 | [Python 3](19/main.py) · [C++](19/solution.cpp) · [Java](19/Solution.java) | [官网通过](https://leetcode.cn/problems/remove-nth-node-from-end-of-list/submissions/764028047/) | 100.00% | 46.55% |
| [20. 有效的括号](20/README.md) | 简单 | 算法 | [Python 3](20/alternative.py) · [C++](20/solution.cpp) · [Java](20/Solution.java) | [官网通过](https://leetcode.cn/problems/valid-parentheses/submissions/764026327/) | 100.00% | 83.63% |
| [21. 合并两个有序链表](21/README.md) | 简单 | 算法 | [Python 3](21/main.py) · [C++](21/solution.cpp) · [Java](21/Solution.java) | [官网通过](https://leetcode.cn/problems/merge-two-sorted-lists/submissions/764027971/) | 100.00% | 85.48% |
| [22. 括号生成](22/README.md) | 中等 | 算法 | [Python 3](22/main.py) · [C++](22/solution.cpp) · [Java](22/Solution.java) | [官网通过](https://leetcode.cn/problems/generate-parentheses/submissions/764029373/) | 100.00% | 82.01% |
| [23. 合并 K 个升序链表](23/README.md) | 困难 | 算法 | [Python 3](23/main.py) · [C++](23/solution.cpp) · [Java](23/Solution.java) | [官网通过](https://leetcode.cn/problems/merge-k-sorted-lists/submissions/764028292/) | 72.32% | 25.57% |
| [24. 两两交换链表中的节点](24/README.md) | 中等 | 算法 | [Python 3](24/alternative.py) · [C++](24/solution.cpp) · [Java](24/Solution.java) | [官网通过](https://leetcode.cn/problems/swap-nodes-in-pairs/submissions/764031859/) | 100.00% | 77.16% |
| [25. K 个一组翻转链表](25/README.md) | 困难 | 算法 | [Python 3](25/main.py) · [C++](25/solution.cpp) · [Java](25/Solution.java) | [官网通过](https://leetcode.cn/problems/reverse-nodes-in-k-group/submissions/764028130/) | 45.07% | 99.59% |
| [26. 删除有序数组中的重复项](26/README.md) | 简单 | 算法 | [Python 3](26/alternative.py) · [C++](26/solution.cpp) · [Java](26/Solution.java) | [官网通过](https://leetcode.cn/problems/remove-duplicates-from-sorted-array/submissions/764158437/) | 63.64% | 27.70% |
| [27. 移除元素](27/README.md) | 简单 | 算法 | [Python 3](27/main.py) · [C++](27/solution.cpp) · [Java](27/Solution.java) | [官网通过](https://leetcode.cn/problems/remove-element/submissions/764033590/) | 100.00% | 43.33% |
| [28. 找出字符串中第一个匹配项的下标](28/README.md) | 简单 | 算法 | [Python 3](28/main.py) · [C++](28/solution.cpp) · [Java](28/Solution.java) | [官网通过](https://leetcode.cn/problems/find-the-index-of-the-first-occurrence-in-a-string/submissions/764033630/) | 100.00% | 90.28% |
| [29. 两数相除](29/README.md) | 中等 | 算法 | [Python 3](29/main.py) · [C++](29/solution.cpp) · [Java](29/Solution.java) | [官网通过](https://leetcode.cn/problems/divide-two-integers/submissions/764033685/) | 100.00% | 97.40% |
| [30. 串联所有单词的子串](30/README.md) | 困难 | 算法 | [Python 3](30/main.py) · [C++](30/solution.cpp) · [Java](30/Solution.java) | [官网通过](https://leetcode.cn/problems/substring-with-concatenation-of-all-words/submissions/764033741/) | 96.21% | 11.68% |
| [31. 下一个排列](31/README.md) | 中等 | 算法 | [Python 3](31/main.py) · [C++](31/solution.cpp) · [Java](31/Solution.java) | [官网通过](https://leetcode.cn/problems/next-permutation/submissions/764031278/) | 100.00% | 78.36% |
| [32. 最长有效括号](32/README.md) | 困难 | 算法 | [Python 3](32/alternative.py) · [C++](32/solution.cpp) · [Java](32/Solution.java) | [官网通过](https://leetcode.cn/problems/longest-valid-parentheses/submissions/764031563/) | 78.35% | 63.16% |
| [33. 搜索旋转排序数组](33/README.md) | 中等 | 算法 | [Python 3](33/main.py) · [C++](33/solution.cpp) · [Java](33/Solution.java) | [官网通过](https://leetcode.cn/problems/search-in-rotated-sorted-array/submissions/764029736/) | 100.00% | 82.65% |
| [34. 在排序数组中查找元素的第一个和最后一个位置](34/README.md) | 中等 | 算法 | [Python 3](34/main.py) · [C++](34/solution.cpp) · [Java](34/Solution.java) | [官网通过](https://leetcode.cn/problems/find-first-and-last-position-of-element-in-sorted-array/submissions/764029686/) | 100.00% | 38.90% |
| [35. 搜索插入位置](35/README.md) | 简单 | 算法 | [Python 3](35/main.py) · [C++](35/solution.cpp) · [Java](35/Solution.java) | [官网通过](https://leetcode.cn/problems/search-insert-position/submissions/764029584/) | 100.00% | 45.08% |
| [36. 有效的数独](36/README.md) | 中等 | 算法 | [Python 3](36/main.py) · [C++](36/solution.cpp) · [Java](36/Solution.java) | [官网通过](https://leetcode.cn/problems/valid-sudoku/submissions/764033787/) | 83.07% | 88.54% |
| [37. 解数独](37/README.md) | 困难 | 算法 | [Python 3](37/main.py) · [C++](37/solution.cpp) · [Java](37/Solution.java) | [官网通过](https://leetcode.cn/problems/sudoku-solver/submissions/764033837/) | 99.51% | 57.91% |
| [38. 外观数列](38/README.md) | 中等 | 算法 | [Python 3](38/main.py) · [C++](38/solution.cpp) · [Java](38/Solution.java) | [官网通过](https://leetcode.cn/problems/count-and-say/submissions/764033889/) | 32.43% | 5.07% |
| [39. 组合总和](39/README.md) | 中等 | 算法 | [Python 3](39/main.py) · [C++](39/solution.cpp) · [Java](39/Solution.java) | [官网通过](https://leetcode.cn/problems/combination-sum/submissions/764029317/) | 92.46% | 76.21% |
| [40. 组合总和 II](40/README.md) | 中等 | 算法 | [Python 3](40/main.py) · [C++](40/solution.cpp) · [Java](40/Solution.java) | [官网通过](https://leetcode.cn/problems/combination-sum-ii/submissions/764033939/) | 90.14% | 9.46% |
| [41. 缺失的第一个正数](41/README.md) | 困难 | 算法 | [Python 3](41/alternative.py) · [C++](41/solution.cpp) · [Java](41/Solution.java) | [官网通过](https://leetcode.cn/problems/first-missing-positive/submissions/764031971/) | 50.15% | 26.22% |
| [42. 接雨水](42/README.md) | 困难 | 算法 | [Python 3](42/main.py) · [C++](42/solution.cpp) · [Java](42/Solution.java) | [官网通过](https://leetcode.cn/problems/trapping-rain-water/submissions/764027173/) | 86.81% | 58.29% |
| [43. 字符串相乘](43/README.md) | 中等 | 算法 | [Python 3](43/main.py) · [C++](43/solution.cpp) · [Java](43/Solution.java) | [官网通过](https://leetcode.cn/problems/multiply-strings/submissions/764033996/) | 99.87% | 33.75% |
| [44. 通配符匹配](44/README.md) | 困难 | 算法 | [Python 3](44/main.py) · [C++](44/solution.cpp) · [Java](44/Solution.java) | [官网通过](https://leetcode.cn/problems/wildcard-matching/submissions/764034047/) | 83.46% | 89.37% |
| [45. 跳跃游戏 II](45/README.md) | 中等 | 算法 | [Python 3](45/main.py) · [C++](45/solution.cpp) · [Java](45/Solution.java) | [官网通过](https://leetcode.cn/problems/jump-game-ii/submissions/764030273/) | 92.07% | 46.49% |
| [46. 全排列](46/README.md) | 中等 | 算法 | [Python 3](46/main.py) · [C++](46/solution.cpp) · [Java](46/Solution.java) | [官网通过](https://leetcode.cn/problems/permutations/submissions/764029178/) | 100.00% | 12.80% |
| [47. 全排列 II](47/README.md) | 中等 | 算法 | [Python 3](47/alternative.py) · [C++](47/solution.cpp) · [Java](47/Solution.java) | [官网通过](https://leetcode.cn/problems/permutations-ii/submissions/764041121/) | 96.58% | 99.93% |
| [48. 旋转图像](48/README.md) | 中等 | 算法 | [Python 3](48/main.py) · [C++](48/solution.cpp) · [Java](48/Solution.java) | [官网通过](https://leetcode.cn/problems/rotate-image/submissions/764027716/) | 100.00% | 84.95% |
| [49. 字母异位词分组](49/README.md) | 中等 | 算法 | [Python 3](49/alternative.py) · [C++](49/solution.cpp) · [Java](49/Solution.java) | [官网通过](https://leetcode.cn/problems/group-anagrams/submissions/764031453/) | 31.84% | 91.40% |
| [50. Pow(x, n)](50/README.md) | 中等 | 算法 | [Python 3](50/main.py) · [C++](50/solution.cpp) · [Java](50/Solution.java) | [官网通过](https://leetcode.cn/problems/powx-n/submissions/764034676/) | 100.00% | 13.32% |
| [51. N 皇后](51/README.md) | 困难 | 算法 | [Python 3](51/main.py) · [C++](51/solution.cpp) · [Java](51/Solution.java) | [官网通过](https://leetcode.cn/problems/n-queens/submissions/764029527/) | 99.96% | 99.82% |
| [52. N 皇后 II](52/README.md) | 困难 | 算法 | [Python 3](52/main.py) · [C++](52/solution.cpp) · [Java](52/Solution.java) | [官网通过](https://leetcode.cn/problems/n-queens-ii/submissions/764034720/) | 97.19% | 89.02% |
| [53. 最大子数组和](53/README.md) | 中等 | 算法 | [Python 3](53/main.py) · [C++](53/solution.cpp) · [Java](53/Solution.java) | [官网通过](https://leetcode.cn/problems/maximum-subarray/submissions/764027385/) | 98.74% | 95.69% |
| [54. 螺旋矩阵](54/README.md) | 中等 | 算法 | [Python 3](54/alternative.py) · [C++](54/solution.cpp) · [Java](54/Solution.java) | [官网通过](https://leetcode.cn/problems/spiral-matrix/submissions/764031627/) | 100.00% | 99.49% |
| [55. 跳跃游戏](55/README.md) | 中等 | 算法 | [Python 3](55/alternative.py) · [C++](55/solution.cpp) · [Java](55/Solution.java) | [官网通过](https://leetcode.cn/problems/jump-game/submissions/764032019/) | 98.25% | 8.73% |
| [56. 合并区间](56/README.md) | 中等 | 算法 | [Python 3](56/alternative.py) · [C++](56/solution.cpp) · [Java](56/Solution.java) | [官网通过](https://leetcode.cn/problems/merge-intervals/submissions/764032068/) | 90.40% | 76.34% |
| [57. 插入区间](57/README.md) | 中等 | 算法 | [Python 3](57/alternative.py) · [C++](57/solution.cpp) · [Java](57/Solution.java) | [官网通过](https://leetcode.cn/problems/insert-interval/submissions/764041173/) | 100.00% | 23.61% |
| [58. 最后一个单词的长度](58/README.md) | 简单 | 算法 | [Python 3](58/main.py) · [C++](58/solution.cpp) · [Java](58/Solution.java) | [官网通过](https://leetcode.cn/problems/length-of-last-word/submissions/764034807/) | 100.00% | 82.57% |
| [59. 螺旋矩阵 II](59/README.md) | 中等 | 算法 | [Python 3](59/main.py) · [C++](59/solution.cpp) · [Java](59/Solution.java) | [官网通过](https://leetcode.cn/problems/spiral-matrix-ii/submissions/764034860/) | 100.00% | 9.97% |
| [60. 排列序列](60/README.md) | 困难 | 算法 | [Python 3](60/main.py) · [C++](60/solution.cpp) · [Java](60/Solution.java) | [官网通过](https://leetcode.cn/problems/permutation-sequence/submissions/764034920/) | 100.00% | 64.27% |
| [61. 旋转链表](61/README.md) | 中等 | 算法 | [Python 3](61/main.py) · [C++](61/solution.cpp) · [Java](61/Solution.java) | [官网通过](https://leetcode.cn/problems/rotate-list/submissions/764034987/) | 100.00% | 22.16% |
| [62. 不同路径](62/README.md) | 中等 | 算法 | [Python 3](62/main.py) · [C++](62/solution.cpp) · [Java](62/Solution.java) | [官网通过](https://leetcode.cn/problems/unique-paths/submissions/764030866/) | 100.00% | 58.29% |
| [63. 不同路径 II](63/README.md) | 中等 | 算法 | [Python 3](63/main.py) · [C++](63/solution.cpp) · [Java](63/Solution.java) | [官网通过](https://leetcode.cn/problems/unique-paths-ii/submissions/764035049/) | 100.00% | 26.14% |
| [64. 最小路径和](64/README.md) | 中等 | 算法 | [Python 3](64/alternative.py) · [C++](64/solution.cpp) · [Java](64/Solution.java) | [官网通过](https://leetcode.cn/problems/minimum-path-sum/submissions/764032129/) | 96.14% | 84.16% |
| [65. 有效数字](65/README.md) | 困难 | 算法 | [Python 3](65/alternative.py) · [C++](65/solution.cpp) · [Java](65/Solution.java) | [官网通过](https://leetcode.cn/problems/valid-number/submissions/764041233/) | 51.94% | 100.00% |
| [66. 加一](66/README.md) | 简单 | 算法 | [Python 3](66/main.py) · [C++](66/solution.cpp) · [Java](66/Solution.java) | [官网通过](https://leetcode.cn/problems/plus-one/submissions/764035171/) | 100.00% | 44.12% |
| [67. 二进制求和](67/README.md) | 中等 | 算法 | [Python 3](67/main.py) · [C++](67/solution.cpp) · [Java](67/Solution.java) | [官网通过](https://leetcode.cn/problems/add-binary/submissions/764035216/) | 100.00% | 26.64% |
| [68. 文本左右对齐](68/README.md) | 困难 | 算法 | [Python 3](68/main.py) · [C++](68/solution.cpp) · [Java](68/Solution.java) | [官网通过](https://leetcode.cn/problems/text-justification/submissions/764035267/) | 100.00% | 47.21% |
| [69. x 的平方根](69/README.md) | 简单 | 算法 | [Python 3](69/main.py) · [C++](69/solution.cpp) · [Java](69/Solution.java) | [官网通过](https://leetcode.cn/problems/sqrtx/submissions/764035319/) | 75.73% | 78.69% |
| [70. 爬楼梯](70/README.md) | 简单 | 算法 | [Python 3](70/main.py) · [C++](70/solution.cpp) · [Java](70/Solution.java) | [官网通过](https://leetcode.cn/problems/climbing-stairs/submissions/764025945/) | 100.00% | 98.92% |
| [71. 简化路径](71/README.md) | 中等 | 算法 | [Python 3](71/main.py) · [C++](71/solution.cpp) · [Java](71/Solution.java) | [官网通过](https://leetcode.cn/problems/simplify-path/submissions/764035382/) | 100.00% | 41.99% |
| [72. 编辑距离](72/README.md) | 中等 | 算法 | [Python 3](72/main.py) · [C++](72/solution.cpp) · [Java](72/Solution.java) | [官网通过](https://leetcode.cn/problems/edit-distance/submissions/764031066/) | 96.47% | 98.61% |
| [73. 矩阵置零](73/README.md) | 中等 | 算法 | [Python 3](73/main.py) · [C++](73/solution.cpp) · [Java](73/Solution.java) | [官网通过](https://leetcode.cn/problems/set-matrix-zeroes/submissions/764027627/) | 62.03% | 45.77% |
| [74. 搜索二维矩阵](74/README.md) | 中等 | 算法 | [Python 3](74/main.py) · [C++](74/solution.cpp) · [Java](74/Solution.java) | [官网通过](https://leetcode.cn/problems/search-a-2d-matrix/submissions/764029636/) | 100.00% | 82.55% |
| [75. 颜色分类](75/README.md) | 中等 | 算法 | [Python 3](75/main.py) · [C++](75/solution.cpp) · [Java](75/Solution.java) | [官网通过](https://leetcode.cn/problems/sort-colors/submissions/764031235/) | 100.00% | 98.62% |
| [76. 最小覆盖子串](76/README.md) | 困难 | 算法 | [Python 3](76/alternative.py) · [C++](76/solution.cpp) · [Java](76/Solution.java) | [官网通过](https://leetcode.cn/problems/minimum-window-substring/submissions/764032186/) | 100.00% | 98.66% |
| [77. 组合](77/README.md) | 中等 | 算法 | [Python 3](77/main.py) · [C++](77/solution.cpp) · [Java](77/Solution.java) | [官网通过](https://leetcode.cn/problems/combinations/submissions/764035433/) | 99.04% | 34.48% |
| [78. 子集](78/README.md) | 中等 | 算法 | [Python 3](78/alternative.py) · [C++](78/solution.cpp) · [Java](78/Solution.java) | [官网通过](https://leetcode.cn/problems/subsets/submissions/764032251/) | 100.00% | 52.67% |
| [79. 单词搜索](79/README.md) | 中等 | 算法 | [Python 3](79/main.py) · [C++](79/solution.cpp) · [Java](79/Solution.java) | [官网通过](https://leetcode.cn/problems/word-search/submissions/764029421/) | 100.00% | 49.19% |
| [80. 删除有序数组中的重复项 II](80/README.md) | 中等 | 算法 | [Python 3](80/main.py) · [C++](80/solution.cpp) · [Java](80/Solution.java) | [官网通过](https://leetcode.cn/problems/remove-duplicates-from-sorted-array-ii/submissions/764035478/) | 79.05% | 44.38% |
| [81. 搜索旋转排序数组 II](81/README.md) | 中等 | 算法 | [Python 3](81/main.py) · [C++](81/solution.cpp) · [Java](81/Solution.java) | [官网通过](https://leetcode.cn/problems/search-in-rotated-sorted-array-ii/submissions/764035527/) | 100.00% | 32.56% |
| [82. 删除排序链表中的重复元素 II](82/README.md) | 中等 | 算法 | [Python 3](82/alternative.py) · [C++](82/solution.cpp) · [Java](82/Solution.java) | [官网通过](https://leetcode.cn/problems/remove-duplicates-from-sorted-list-ii/submissions/764041293/) | 100.00% | 80.01% |
| [83. 删除排序链表中的重复元素](83/README.md) | 简单 | 算法 | [Python 3](83/main.py) · [C++](83/solution.cpp) · [Java](83/Solution.java) | [官网通过](https://leetcode.cn/problems/remove-duplicates-from-sorted-list/submissions/764035630/) | 100.00% | 42.79% |
| [84. 柱状图中最大的矩形](84/README.md) | 困难 | 算法 | [Python 3](84/alternative.py) · [C++](84/solution.cpp) · [Java](84/Solution.java) | [官网通过](https://leetcode.cn/problems/largest-rectangle-in-histogram/submissions/764031503/) | 99.98% | 97.29% |
| [85. 最大矩形](85/README.md) | 困难 | 算法 | [Python 3](85/main.py) · [C++](85/solution.cpp) · [Java](85/Solution.java) | [官网通过](https://leetcode.cn/problems/maximal-rectangle/submissions/764035689/) | 98.15% | 95.37% |
| [86. 分隔链表](86/README.md) | 中等 | 算法 | [Python 3](86/main.py) · [C++](86/solution.cpp) · [Java](86/Solution.java) | [官网通过](https://leetcode.cn/problems/partition-list/submissions/764035748/) | 100.00% | 41.61% |
| [87. 扰乱字符串](87/README.md) | 困难 | 算法 | [Python 3](87/main.py) · [C++](87/solution.cpp) · [Java](87/Solution.java) | [官网通过](https://leetcode.cn/problems/scramble-string/submissions/764035792/) | 98.75% | 75.00% |
| [88. 合并两个有序数组](88/README.md) | 简单 | 算法 | [Python 3](88/main.py) · [C++](88/solution.cpp) · [Java](88/Solution.java) | [官网通过](https://leetcode.cn/problems/merge-sorted-array/submissions/764035842/) | 100.00% | 97.11% |
| [89. 格雷编码](89/README.md) | 中等 | 算法 | [Python 3](89/main.py) · [C++](89/solution.cpp) · [Java](89/Solution.java) | [官网通过](https://leetcode.cn/problems/gray-code/submissions/764035908/) | 73.54% | 40.74% |
| [90. 子集 II](90/README.md) | 中等 | 算法 | [Python 3](90/main.py) · [C++](90/solution.cpp) · [Java](90/Solution.java) | [官网通过](https://leetcode.cn/problems/subsets-ii/submissions/764035978/) | 100.00% | 99.64% |
| [91. 解码方法](91/README.md) | 中等 | 算法 | [Python 3](91/alternative.py) · [C++](91/solution.cpp) · [Java](91/Solution.java) | [官网通过](https://leetcode.cn/problems/decode-ways/submissions/764041346/) | 44.32% | 89.72% |
| [92. 反转链表 II](92/README.md) | 中等 | 算法 | [Python 3](92/main.py) · [C++](92/solution.cpp) · [Java](92/Solution.java) | [官网通过](https://leetcode.cn/problems/reverse-linked-list-ii/submissions/764036111/) | 100.00% | 82.89% |
| [93. 复原 IP 地址](93/README.md) | 中等 | 算法 | [Python 3](93/alternative.py) · [C++](93/solution.cpp) · [Java](93/Solution.java) | [官网通过](https://leetcode.cn/problems/restore-ip-addresses/submissions/764158509/) | 100.00% | 99.00% |
| [94. 二叉树的中序遍历](94/README.md) | 简单 | 算法 | [Python 3](94/main.py) · [C++](94/solution.cpp) · [Java](94/Solution.java) | [官网通过](https://leetcode.cn/problems/binary-tree-inorder-traversal/submissions/764028347/) | 100.00% | 46.91% |
| [95. 不同的二叉搜索树 II](95/README.md) | 中等 | 算法 | [Python 3](95/main.py) · [C++](95/solution.cpp) · [Java](95/Solution.java) | [官网通过](https://leetcode.cn/problems/unique-binary-search-trees-ii/submissions/764036230/) | 81.80% | 6.26% |
| [96. 不同的二叉搜索树](96/README.md) | 中等 | 算法 | [Python 3](96/main.py) · [C++](96/solution.cpp) · [Java](96/Solution.java) | [官网通过](https://leetcode.cn/problems/unique-binary-search-trees/submissions/764036300/) | 100.00% | 46.41% |
| [97. 交错字符串](97/README.md) | 中等 | 算法 | [Python 3](97/alternative.py) · [C++](97/solution.cpp) · [Java](97/Solution.java) | [官网通过](https://leetcode.cn/problems/interleaving-string/submissions/764158576/) | 100.00% | 90.40% |
| [98. 验证二叉搜索树](98/README.md) | 中等 | 算法 | [Python 3](98/alternative.py) · [C++](98/solution.cpp) · [Java](98/Solution.java) | [官网通过](https://leetcode.cn/problems/validate-binary-search-tree/submissions/764032308/) | 100.00% | 34.85% |
| [99. 恢复二叉搜索树](99/README.md) | 中等 | 算法 | [Python 3](99/main.py) · [C++](99/solution.cpp) · [Java](99/Solution.java) | [官网通过](https://leetcode.cn/problems/recover-binary-search-tree/submissions/764036427/) | 71.82% | 93.18% |
| [100. 相同的树](100/README.md) | 简单 | 算法 | [Python 3](100/main.py) · [C++](100/solution.cpp) · [Java](100/Solution.java) | [官网通过](https://leetcode.cn/problems/same-tree/submissions/764036479/) | 100.00% | 33.12% |

</div>

<a id="range-101"></a>

## 第 101–200 题

<div align="center">

| 题目 | 难度 | 类别 | 源码 | 主语言验证 | 时间击败 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [101. 对称二叉树](101/README.md) | 简单 | 算法 | [Python 3](101/main.py) · [C++](101/solution.cpp) · [Java](101/Solution.java) | [官网通过](https://leetcode.cn/problems/symmetric-tree/submissions/764028486/) | 100.00% | 85.94% |
| [102. 二叉树的层序遍历](102/README.md) | 中等 | 算法 | [Python 3](102/alternative.py) · [C++](102/solution.cpp) · [Java](102/Solution.java) | [官网通过](https://leetcode.cn/problems/binary-tree-level-order-traversal/submissions/764026418/) | 100.00% | 86.01% |
| [103. 二叉树的锯齿形层序遍历](103/README.md) | 中等 | 算法 | [Python 3](103/alternative.py) · [C++](103/solution.cpp) · [Java](103/Solution.java) | [官网通过](https://leetcode.cn/problems/binary-tree-zigzag-level-order-traversal/submissions/764041417/) | 100.00% | 87.15% |
| [104. 二叉树的最大深度](104/README.md) | 简单 | 算法 | [Python 3](104/main.py) · [C++](104/solution.cpp) · [Java](104/Solution.java) | [官网通过](https://leetcode.cn/problems/maximum-depth-of-binary-tree/submissions/764028400/) | 100.00% | 94.39% |
| [105. 从前序与中序遍历序列构造二叉树](105/README.md) | 中等 | 算法 | [Python 3](105/main.py) · [C++](105/solution.cpp) · [Java](105/Solution.java) | [官网通过](https://leetcode.cn/problems/construct-binary-tree-from-preorder-and-inorder-traversal/submissions/764028877/) | 90.52% | 98.81% |
| [106. 从中序与后序遍历序列构造二叉树](106/README.md) | 中等 | 算法 | [Python 3](106/main.py) · [C++](106/solution.cpp) · [Java](106/Solution.java) | [官网通过](https://leetcode.cn/problems/construct-binary-tree-from-inorder-and-postorder-traversal/submissions/764036593/) | 91.95% | 99.65% |
| [107. 二叉树的层序遍历 II](107/README.md) | 中等 | 算法 | [Python 3](107/main.py) · [C++](107/solution.cpp) · [Java](107/Solution.java) | [官网通过](https://leetcode.cn/problems/binary-tree-level-order-traversal-ii/submissions/764036650/) | 100.00% | 48.38% |
| [108. 将有序数组转换为二叉搜索树](108/README.md) | 简单 | 算法 | [Python 3](108/main.py) · [C++](108/solution.cpp) · [Java](108/Solution.java) | [官网通过](https://leetcode.cn/problems/convert-sorted-array-to-binary-search-tree/submissions/764028599/) | 100.00% | 34.09% |
| [109. 有序链表转换二叉搜索树](109/README.md) | 中等 | 算法 | [Python 3](109/main.py) · [C++](109/solution.cpp) · [Java](109/Solution.java) | [官网通过](https://leetcode.cn/problems/convert-sorted-list-to-binary-search-tree/submissions/764036710/) | 83.54% | 66.77% |
| [110. 平衡二叉树](110/README.md) | 简单 | 算法 | [Python 3](110/alternative.py) · [C++](110/solution.cpp) · [Java](110/Solution.java) | [官网通过](https://leetcode.cn/problems/balanced-binary-tree/submissions/764041477/) | 100.00% | 74.73% |
| [111. 二叉树的最小深度](111/README.md) | 简单 | 算法 | [Python 3](111/main.py) · [C++](111/solution.cpp) · [Java](111/Solution.java) | [官网通过](https://leetcode.cn/problems/minimum-depth-of-binary-tree/submissions/764036833/) | 84.94% | 97.97% |
| [112. 路径总和](112/README.md) | 简单 | 算法 | [Python 3](112/alternative.py) · [C++](112/solution.cpp) · [Java](112/Solution.java) | [官网通过](https://leetcode.cn/problems/path-sum/submissions/764041540/) | 100.00% | 77.10% |
| [113. 路径总和 II](113/README.md) | 中等 | 算法 | [Python 3](113/alternative.py) · [C++](113/solution.cpp) · [Java](113/Solution.java) | [官网通过](https://leetcode.cn/problems/path-sum-ii/submissions/764144974/) | 52.57% | 92.73% |
| [114. 二叉树展开为链表](114/README.md) | 中等 | 算法 | [Python 3](114/main.py) · [C++](114/solution.cpp) · [Java](114/Solution.java) | [官网通过](https://leetcode.cn/problems/flatten-binary-tree-to-linked-list/submissions/764028827/) | 100.00% | 88.50% |
| [115. 不同的子序列](115/README.md) | 困难 | 算法 | [Python 3](115/main.py) · [C++](115/solution.cpp) · [Java](115/Solution.java) | [官网通过](https://leetcode.cn/problems/distinct-subsequences/submissions/764037040/) | 81.41% | 92.01% |
| [116. 填充每个节点的下一个右侧节点指针](116/README.md) | 中等 | 算法 | [Python 3](116/alternative.py) · [C++](116/solution.cpp) · [Java](116/Solution.java) | [官网通过](https://leetcode.cn/problems/populating-next-right-pointers-in-each-node/submissions/764158636/) | 73.28% | 71.71% |
| [117. 填充每个节点的下一个右侧节点指针 II](117/README.md) | 中等 | 算法 | [Python 3](117/alternative.py) · [C++](117/solution.cpp) · [Java](117/Solution.java) | [官网通过](https://leetcode.cn/problems/populating-next-right-pointers-in-each-node-ii/submissions/764145063/) | 81.10% | 21.20% |
| [118. 杨辉三角](118/README.md) | 简单 | 算法 | [Python 3](118/main.py) · [C++](118/solution.cpp) · [Java](118/Solution.java) | [官网通过](https://leetcode.cn/problems/pascals-triangle/submissions/764030388/) | 100.00% | 84.22% |
| [119. 杨辉三角 II](119/README.md) | 简单 | 算法 | [Python 3](119/main.py) · [C++](119/solution.cpp) · [Java](119/Solution.java) | [官网通过](https://leetcode.cn/problems/pascals-triangle-ii/submissions/764037233/) | 100.00% | 45.56% |
| [120. 三角形最小路径和](120/README.md) | 中等 | 算法 | [Python 3](120/main.py) · [C++](120/solution.cpp) · [Java](120/Solution.java) | [官网通过](https://leetcode.cn/problems/triangle/submissions/764037290/) | 78.62% | 70.02% |
| [121. 买卖股票的最佳时机](121/README.md) | 简单 | 算法 | [Python 3](121/main.py) · [C++](121/solution.cpp) · [Java](121/Solution.java) | [官网通过](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock/submissions/764030170/) | 96.74% | 92.83% |
| [122. 买卖股票的最佳时机 II](122/README.md) | 中等 | 算法 | [Python 3](122/main.py) · [C++](122/solution.cpp) · [Java](122/Solution.java) | [官网通过](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-ii/submissions/764037343/) | 84.78% | 84.70% |
| [123. 买卖股票的最佳时机 III](123/README.md) | 困难 | 算法 | [Python 3](123/main.py) · [C++](123/solution.cpp) · [Java](123/Solution.java) | [官网通过](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-iii/submissions/764037418/) | 99.93% | 98.71% |
| [124. 二叉树中的最大路径和](124/README.md) | 困难 | 算法 | [Python 3](124/alternative.py) · [C++](124/solution.cpp) · [Java](124/Solution.java) | [官网通过](https://leetcode.cn/problems/binary-tree-maximum-path-sum/submissions/764031745/) | 93.14% | 67.77% |
| [125. 验证回文串](125/README.md) | 简单 | 算法 | [Python 3](125/alternative.py) · [C++](125/solution.cpp) · [Java](125/Solution.java) | [官网通过](https://leetcode.cn/problems/valid-palindrome/submissions/764041610/) | 99.62% | 97.61% |
| [126. 单词接龙 II](126/README.md) | 困难 | 算法 | [Python 3](126/main.py) · [C++](126/solution.cpp) · [Java](126/Solution.java) | [官网通过](https://leetcode.cn/problems/word-ladder-ii/submissions/764037541/) | 78.95% | 52.63% |
| [127. 单词接龙](127/README.md) | 困难 | 算法 | [Python 3](127/main.py) · [C++](127/solution.cpp) · [Java](127/Solution.java) | [官网通过](https://leetcode.cn/problems/word-ladder/submissions/764037601/) | 84.70% | 18.15% |
| [128. 最长连续序列](128/README.md) | 中等 | 算法 | [Python 3](128/main.py) · [C++](128/solution.cpp) · [Java](128/Solution.java) | [官网通过](https://leetcode.cn/problems/longest-consecutive-sequence/submissions/764026882/) | 77.49% | 53.99% |
| [129. 求根节点到叶节点数字之和](129/README.md) | 中等 | 算法 | [Python 3](129/main.py) · [C++](129/solution.cpp) · [Java](129/Solution.java) | [官网通过](https://leetcode.cn/problems/sum-root-to-leaf-numbers/submissions/764037653/) | 100.00% | 88.52% |
| [130. 被围绕的区域](130/README.md) | 中等 | 算法 | [Python 3](130/main.py) · [C++](130/solution.cpp) · [Java](130/Solution.java) | [官网通过](https://leetcode.cn/problems/surrounded-regions/submissions/764037715/) | 86.70% | 83.21% |
| [131. 分割回文串](131/README.md) | 中等 | 算法 | [Python 3](131/main.py) · [C++](131/solution.cpp) · [Java](131/Solution.java) | [官网通过](https://leetcode.cn/problems/palindrome-partitioning/submissions/764029485/) | 99.58% | 5.12% |
| [132. 分割回文串 II](132/README.md) | 困难 | 算法 | [Python 3](132/main.py) · [C++](132/solution.cpp) · [Java](132/Solution.java) | [官网通过](https://leetcode.cn/problems/palindrome-partitioning-ii/submissions/764037780/) | 90.93% | 91.71% |
| [133. 克隆图](133/README.md) | 中等 | 算法 | [Python 3](133/alternative.py) · [C++](133/solution.cpp) · [Java](133/Solution.java) | [官网通过](https://leetcode.cn/problems/clone-graph/submissions/764041649/) | 91.90% | 83.94% |
| [134. 加油站](134/README.md) | 中等 | 算法 | [Python 3](134/alternative.py) · [C++](134/solution.cpp) · [Java](134/Solution.java) | [官网通过](https://leetcode.cn/problems/gas-station/submissions/764041699/) | 87.42% | 50.99% |
| [135. 分发糖果](135/README.md) | 困难 | 算法 | [Python 3](135/main.py) · [C++](135/solution.cpp) · [Java](135/Solution.java) | [官网通过](https://leetcode.cn/problems/candy/submissions/764037958/) | 98.63% | 36.82% |
| [136. 只出现一次的数字](136/README.md) | 简单 | 算法 | [Python 3](136/main.py) · [C++](136/solution.cpp) · [Java](136/Solution.java) | [官网通过](https://leetcode.cn/problems/single-number/submissions/764031120/) | 67.71% | 54.56% |
| [137. 只出现一次的数字 II](137/README.md) | 中等 | 算法 | [Python 3](137/main.py) · [C++](137/solution.cpp) · [Java](137/Solution.java) | [官网通过](https://leetcode.cn/problems/single-number-ii/submissions/764038021/) | 61.90% | 12.04% |
| [138. 随机链表的复制](138/README.md) | 中等 | 算法 | [Python 3](138/main.py) · [C++](138/solution.cpp) · [Java](138/Solution.java) | [官网通过](https://leetcode.cn/problems/copy-list-with-random-pointer/submissions/764028178/) | 43.57% | 28.10% |
| [139. 单词拆分](139/README.md) | 中等 | 算法 | [Python 3](139/main.py) · [C++](139/solution.cpp) · [Java](139/Solution.java) | [官网通过](https://leetcode.cn/problems/word-break/submissions/764030617/) | 100.00% | 82.25% |
| [140. 单词拆分 II](140/README.md) | 困难 | 算法 | [Python 3](140/main.py) · [C++](140/solution.cpp) · [Java](140/Solution.java) | [官网通过](https://leetcode.cn/problems/word-break-ii/submissions/764038080/) | 100.00% | 100.00% |
| [141. 环形链表](141/README.md) | 简单 | 算法 | [Python 3](141/main.py) · [C++](141/solution.cpp) · [Java](141/Solution.java) | [官网通过](https://leetcode.cn/problems/linked-list-cycle/submissions/764027885/) | 86.83% | 62.76% |
| [142. 环形链表 II](142/README.md) | 中等 | 算法 | [Python 3](142/main.py) · [C++](142/solution.cpp) · [Java](142/Solution.java) | [官网通过](https://leetcode.cn/problems/linked-list-cycle-ii/submissions/764027918/) | 67.41% | 66.62% |
| [143. 重排链表](143/README.md) | 中等 | 算法 | [Python 3](143/main.py) · [C++](143/solution.cpp) · [Java](143/Solution.java) | [官网通过](https://leetcode.cn/problems/reorder-list/submissions/764038135/) | 52.44% | 7.65% |
| [144. 二叉树的前序遍历](144/README.md) | 简单 | 算法 | [Python 3](144/main.py) · [C++](144/solution.cpp) · [Java](144/Solution.java) | [官网通过](https://leetcode.cn/problems/binary-tree-preorder-traversal/submissions/764038198/) | 100.00% | 86.11% |
| [145. 二叉树的后序遍历](145/README.md) | 简单 | 算法 | [Python 3](145/main.py) · [C++](145/solution.cpp) · [Java](145/Solution.java) | [官网通过](https://leetcode.cn/problems/binary-tree-postorder-traversal/submissions/764038265/) | 100.00% | 47.92% |
| [146. LRU 缓存](146/README.md) | 中等 | 算法 | [Python 3](146/alternative.py) · [C++](146/solution.cpp) · [Java](146/Solution.java) | [官网通过](https://leetcode.cn/problems/lru-cache/submissions/764026631/) | 85.36% | 42.42% |
| [147. 对链表进行插入排序](147/README.md) | 中等 | 算法 | [Python 3](147/main.py) · [C++](147/solution.cpp) · [Java](147/Solution.java) | [官网通过](https://leetcode.cn/problems/insertion-sort-list/submissions/764038308/) | 83.76% | 15.90% |
| [148. 排序链表](148/README.md) | 中等 | 算法 | [Python 3](148/alternative.py) · [C++](148/solution.cpp) · [Java](148/Solution.java) | [官网通过](https://leetcode.cn/problems/sort-list/submissions/764031696/) | 95.55% | 14.30% |
| [149. 直线上最多的点数](149/README.md) | 困难 | 算法 | [Python 3](149/main.py) · [C++](149/solution.cpp) · [Java](149/Solution.java) | [官网通过](https://leetcode.cn/problems/max-points-on-a-line/submissions/764038380/) | 93.63% | 86.77% |
| [150. 逆波兰表达式求值](150/README.md) | 中等 | 算法 | [Python 3](150/main.py) · [C++](150/solution.cpp) · [Java](150/Solution.java) | [官网通过](https://leetcode.cn/problems/evaluate-reverse-polish-notation/submissions/764038424/) | 71.91% | 79.20% |
| [151. 反转字符串中的单词](151/README.md) | 中等 | 算法 | [Python 3](151/main.py) · [C++](151/solution.cpp) · [Java](151/Solution.java) | [官网通过](https://leetcode.cn/problems/reverse-words-in-a-string/submissions/764038490/) | 100.00% | 41.75% |
| [152. 乘积最大子数组](152/README.md) | 中等 | 算法 | [Python 3](152/main.py) · [C++](152/solution.cpp) · [Java](152/Solution.java) | [官网通过](https://leetcode.cn/problems/maximum-product-subarray/submissions/764030733/) | 97.02% | 98.90% |
| [153. 寻找旋转排序数组中的最小值](153/README.md) | 中等 | 算法 | [Python 3](153/main.py) · [C++](153/solution.cpp) · [Java](153/Solution.java) | [官网通过](https://leetcode.cn/problems/find-minimum-in-rotated-sorted-array/submissions/764029784/) | 100.00% | 38.18% |
| [154. 寻找旋转排序数组中的最小值 II](154/README.md) | 困难 | 算法 | [Python 3](154/main.py) · [C++](154/solution.cpp) · [Java](154/Solution.java) | [官网通过](https://leetcode.cn/problems/find-minimum-in-rotated-sorted-array-ii/submissions/764038555/) | 100.00% | 86.22% |
| [155. 最小栈](155/README.md) | 中等 | 算法 | [Python 3](155/main.py) · [C++](155/solution.cpp) · [Java](155/Solution.java) | [官网通过](https://leetcode.cn/problems/min-stack/submissions/764029867/) | 75.27% | 59.32% |
| [156. 上下翻转二叉树](156/README.md) | 中等 | 算法 | [Python 3](156/solution.py) · [C++](156/solution.cpp) · [Java](156/Solution.java) | 会员 · 本地 | — | — |
| [157. 用 Read4 读取 N 个字符](157/README.md) | 简单 | 算法 | [Python 3](157/solution.py) · [C++](157/solution.cpp) · [Java](157/Solution.java) | 会员 · 本地 | — | — |
| [158. 用 Read4 读取 N 个字符 II - 多次调用](158/README.md) | 困难 | 算法 | [Python 3](158/solution.py) · [C++](158/solution.cpp) · [Java](158/Solution.java) | 会员 · 本地 | — | — |
| [159. 至多包含两个不同字符的最长子串](159/README.md) | 中等 | 算法 | [Python 3](159/solution.py) · [C++](159/solution.cpp) · [Java](159/Solution.java) | 会员 · 本地 | — | — |
| [160. 相交链表](160/README.md) | 简单 | 算法 | [Python 3](160/main.py) · [C++](160/solution.cpp) · [Java](160/Solution.java) | [官网通过](https://leetcode.cn/problems/intersection-of-two-linked-lists/submissions/764027811/) | 69.86% | 9.88% |
| [161. 相隔为 1 的编辑距离](161/README.md) | 中等 | 算法 | [Python 3](161/solution.py) · [C++](161/solution.cpp) · [Java](161/Solution.java) | 会员 · 本地 | — | — |
| [162. 寻找峰值](162/README.md) | 中等 | 算法 | [Python 3](162/main.py) · [C++](162/solution.cpp) · [Java](162/Solution.java) | [官网通过](https://leetcode.cn/problems/find-peak-element/submissions/764038621/) | 100.00% | 99.40% |
| [163. 缺失的区间](163/README.md) | 简单 | 算法 | [Python 3](163/solution.py) · [C++](163/solution.cpp) · [Java](163/Solution.java) | 会员 · 本地 | — | — |
| [164. 最大间距](164/README.md) | 中等 | 算法 | [Python 3](164/main.py) · [C++](164/solution.cpp) · [Java](164/Solution.java) | [官网通过](https://leetcode.cn/problems/maximum-gap/submissions/764038681/) | 98.48% | 83.89% |
| [165. 比较版本号](165/README.md) | 中等 | 算法 | [Python 3](165/main.py) · [C++](165/solution.cpp) · [Java](165/Solution.java) | [官网通过](https://leetcode.cn/problems/compare-version-numbers/submissions/764038726/) | 100.00% | 49.74% |
| [166. 分数到小数](166/README.md) | 中等 | 算法 | [Python 3](166/alternative.py) · [C++](166/solution.cpp) · [Java](166/Solution.java) | [官网通过](https://leetcode.cn/problems/fraction-to-recurring-decimal/submissions/764041810/) | 100.00% | 77.19% |
| [167. 两数之和 II - 输入有序数组](167/README.md) | 中等 | 算法 | [Python 3](167/alternative.py) · [C++](167/solution.cpp) · [Java](167/Solution.java) | [官网通过](https://leetcode.cn/problems/two-sum-ii-input-array-is-sorted/submissions/764041859/) | 100.00% | 5.49% |
| [168. Excel 表列名称](168/README.md) | 简单 | 算法 | [Python 3](168/main.py) · [C++](168/solution.cpp) · [Java](168/Solution.java) | [官网通过](https://leetcode.cn/problems/excel-sheet-column-title/submissions/764038912/) | 100.00% | 39.82% |
| [169. 多数元素](169/README.md) | 简单 | 算法 | [Python 3](169/alternative.py) · [C++](169/solution.cpp) · [Java](169/Solution.java) | [官网通过](https://leetcode.cn/problems/majority-element/submissions/764032463/) | 57.73% | 69.25% |
| [170. 两数之和 III - 数据结构设计](170/README.md) | 简单 | 算法 | [Python 3](170/solution.py) · [C++](170/solution.cpp) · [Java](170/Solution.java) | 会员 · 本地 | — | — |
| [171. Excel 表列序号](171/README.md) | 简单 | 算法 | [Python 3](171/alternative.py) · [C++](171/solution.cpp) · [Java](171/Solution.java) | [官网通过](https://leetcode.cn/problems/excel-sheet-column-number/submissions/764041930/) | 100.00% | 10.38% |
| [172. 阶乘后的零](172/README.md) | 中等 | 算法 | [Python 3](172/main.py) · [C++](172/solution.cpp) · [Java](172/Solution.java) | [官网通过](https://leetcode.cn/problems/factorial-trailing-zeroes/submissions/764039031/) | 100.00% | 80.71% |
| [173. 二叉搜索树迭代器](173/README.md) | 中等 | 算法 | [Python 3](173/main.py) · [C++](173/solution.cpp) · [Java](173/Solution.java) | [官网通过](https://leetcode.cn/problems/binary-search-tree-iterator/submissions/764039086/) | 76.13% | 42.96% |
| [174. 地下城游戏](174/README.md) | 困难 | 算法 | [Python 3](174/main.py) · [C++](174/solution.cpp) · [Java](174/Solution.java) | [官网通过](https://leetcode.cn/problems/dungeon-game/submissions/764039154/) | 88.55% | 99.24% |
| [175. 组合两个表](175/README.md) | 简单 | 数据库 | [PostgreSQL](175/solution.sql) · [Pandas](175/pandas_answer.py) | [官网通过](https://leetcode.cn/problems/combine-two-tables/submissions/764162016/) | 14.20% | 100.00% |
| [176. 第二高的薪水](176/README.md) | 中等 | 数据库 | [PostgreSQL](176/solution.sql) · [Pandas](176/pandas_answer.py) | [官网通过](https://leetcode.cn/problems/second-highest-salary/submissions/764162158/) | 6.83% | 100.00% |
| [177. 第N高的薪水](177/README.md) | 中等 | 数据库 | [PostgreSQL](177/solution.sql) · [Pandas](177/pandas_answer.py) | [官网通过](https://leetcode.cn/problems/nth-highest-salary/submissions/764162271/) | 44.16% | 100.00% |
| [178. 分数排名](178/README.md) | 中等 | 数据库 | [PostgreSQL](178/solution.sql) · [Pandas](178/pandas_answer.py) | [官网通过](https://leetcode.cn/problems/rank-scores/submissions/764162391/) | 10.71% | 100.00% |
| [179. 最大数](179/README.md) | 中等 | 算法 | [Python 3](179/main.py) · [C++](179/solution.cpp) · [Java](179/Solution.java) | [官网通过](https://leetcode.cn/problems/largest-number/submissions/764039218/) | 84.18% | 99.87% |
| [180. 连续出现的数字](180/README.md) | 中等 | 数据库 | [PostgreSQL](180/solution.sql) · [Pandas](180/pandas_answer.py) | [官网通过](https://leetcode.cn/problems/consecutive-numbers/submissions/764162525/) | 52.59% | 100.00% |
| [181. 超过经理收入的员工](181/README.md) | 简单 | 数据库 | [PostgreSQL](181/solution.sql) · [Pandas](181/pandas_answer.py) | [官网通过](https://leetcode.cn/problems/employees-earning-more-than-their-managers/submissions/764162667/) | 52.29% | 100.00% |
| [182. 查找重复的电子邮箱](182/README.md) | 简单 | 数据库 | [PostgreSQL](182/solution.sql) · [Pandas](182/pandas_answer.py) | [官网通过](https://leetcode.cn/problems/duplicate-emails/submissions/764162820/) | 59.57% | 100.00% |
| [183. 从不订购的客户](183/README.md) | 简单 | 数据库 | [PostgreSQL](183/solution.sql) · [Pandas](183/pandas_answer.py) | [官网通过](https://leetcode.cn/problems/customers-who-never-order/submissions/764162935/) | 47.92% | 100.00% |
| [184. 部门工资最高的员工](184/README.md) | 中等 | 数据库 | [PostgreSQL](184/solution.sql) · [Pandas](184/pandas_answer.py) | [官网通过](https://leetcode.cn/problems/department-highest-salary/submissions/764163070/) | 38.75% | 100.00% |
| [185. 部门工资前三高的所有员工](185/README.md) | 困难 | 数据库 | [PostgreSQL](185/solution.sql) · [Pandas](185/pandas_answer.py) | [官网通过](https://leetcode.cn/problems/department-top-three-salaries/submissions/764163212/) | 47.17% | 100.00% |
| [186. 反转字符串中的单词 II](186/README.md) | 中等 | 算法 | [Python 3](186/solution.py) · [C++](186/solution.cpp) · [Java](186/Solution.java) | 会员 · 本地 | — | — |
| [187. 重复的DNA序列](187/README.md) | 中等 | 算法 | [Python 3](187/main.py) · [C++](187/solution.cpp) · [Java](187/Solution.java) | [官网通过](https://leetcode.cn/problems/repeated-dna-sequences/submissions/764039282/) | 93.03% | 83.33% |
| [188. 买卖股票的最佳时机 IV](188/README.md) | 困难 | 算法 | [Python 3](188/main.py) · [C++](188/solution.cpp) · [Java](188/Solution.java) | [官网通过](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-iv/submissions/764039350/) | 99.56% | 80.63% |
| [189. 轮转数组](189/README.md) | 中等 | 算法 | [Python 3](189/main.py) · [C++](189/solution.cpp) · [Java](189/Solution.java) | [官网通过](https://leetcode.cn/problems/rotate-array/submissions/764027491/) | 67.66% | 16.53% |
| [190. 颠倒二进制位](190/README.md) | 简单 | 算法 | [Python 3](190/main.py) · [C++](190/solution.cpp) · [Java](190/Solution.java) | [官网通过](https://leetcode.cn/problems/reverse-bits/submissions/764039420/) | 100.00% | 81.96% |
| [191. 位1的个数](191/README.md) | 简单 | 算法 | [Python 3](191/main.py) · [C++](191/solution.cpp) · [Java](191/Solution.java) | [官网通过](https://leetcode.cn/problems/number-of-1-bits/submissions/764039481/) | 100.00% | 87.68% |
| [192. 统计词频](192/README.md) | 中等 | Shell | [Bash](192/solution.sh) | [官网通过](https://leetcode.cn/problems/word-frequency/submissions/764163346/) | 96.56% | 63.61% |
| [193. 有效电话号码](193/README.md) | 简单 | Shell | [Bash](193/solution.sh) | [官网通过](https://leetcode.cn/problems/valid-phone-numbers/submissions/764163412/) | 83.01% | 99.76% |
| [194. 转置文件](194/README.md) | 中等 | Shell | [Bash](194/solution.sh) | [官网通过](https://leetcode.cn/problems/transpose-file/submissions/764163474/) | 79.26% | 57.45% |
| [195. 第十行](195/README.md) | 简单 | Shell | [Bash](195/solution.sh) | [官网通过](https://leetcode.cn/problems/tenth-line/submissions/764163554/) | 69.75% | 98.77% |
| [196. 删除重复的电子邮箱](196/README.md) | 简单 | 数据库 | [PostgreSQL](196/solution.sql) · [Pandas](196/pandas_answer.py) | [官网通过](https://leetcode.cn/problems/delete-duplicate-emails/submissions/764163626/) | 48.78% | 100.00% |
| [197. 上升的温度](197/README.md) | 简单 | 数据库 | [PostgreSQL](197/solution.sql) · [Pandas](197/pandas_answer.py) | [官网通过](https://leetcode.cn/problems/rising-temperature/submissions/764163791/) | 65.06% | 100.00% |
| [198. 打家劫舍](198/README.md) | 中等 | 算法 | [Python 3](198/main.py) · [C++](198/solution.cpp) · [Java](198/Solution.java) | [官网通过](https://leetcode.cn/problems/house-robber/submissions/764030441/) | 100.00% | 87.11% |
| [199. 二叉树的右视图](199/README.md) | 中等 | 算法 | [Python 3](199/main.py) · [C++](199/solution.cpp) · [Java](199/Solution.java) | [官网通过](https://leetcode.cn/problems/binary-tree-right-side-view/submissions/764028780/) | 100.00% | 99.62% |
| [200. 岛屿数量](200/README.md) | 中等 | 算法 | [Python 3](200/main.py) · [C++](200/solution.cpp) · [Java](200/Solution.java) | [官网通过](https://leetcode.cn/problems/number-of-islands/submissions/764025858/) | 96.83% | 99.21% |

</div>

<a id="range-201"></a>

## 第 201–300 题

<div align="center">

| 题目 | 难度 | 类别 | 源码 | 主语言验证 | 时间击败 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [201. 数字范围按位与](201/README.md) | 中等 | 算法 | [Python 3](201/main.py) · [C++](201/solution.cpp) · [Java](201/Solution.java) | [官网通过](https://leetcode.cn/problems/bitwise-and-of-numbers-range/submissions/764042130/) | 80.47% | 43.57% |
| [202. 快乐数](202/README.md) | 简单 | 算法 | [Python 3](202/alternative.py) · [C++](202/solution.cpp) · [Java](202/Solution.java) | [官网通过](https://leetcode.cn/problems/happy-number/submissions/764145122/) | 100.00% | 35.35% |
| [203. 移除链表元素](203/README.md) | 简单 | 算法 | [Python 3](203/alternative.py) · [C++](203/solution.cpp) · [Java](203/Solution.java) | [官网通过](https://leetcode.cn/problems/remove-linked-list-elements/submissions/764158776/) | 100.00% | 73.50% |
| [204. 计数质数](204/README.md) | 中等 | 算法 | [Python 3](204/main.py) · [C++](204/solution.cpp) · [Java](204/Solution.java) | [官网通过](https://leetcode.cn/problems/count-primes/submissions/764039533/) | 97.84% | 99.62% |
| [205. 同构字符串](205/README.md) | 简单 | 算法 | [Python 3](205/main.py) · [C++](205/solution.cpp) · [Java](205/Solution.java) | [官网通过](https://leetcode.cn/problems/isomorphic-strings/submissions/764039593/) | 95.32% | 14.73% |
| [206. 反转链表](206/README.md) | 简单 | 算法 | [Python 3](206/alternative.py) · [C++](206/solution.cpp) · [Java](206/Solution.java) | [官网通过](https://leetcode.cn/problems/reverse-linked-list/submissions/764026370/) | 100.00% | 14.39% |
| [207. 课程表](207/README.md) | 中等 | 算法 | [Python 3](207/main.py) · [C++](207/solution.cpp) · [Java](207/Solution.java) | [官网通过](https://leetcode.cn/problems/course-schedule/submissions/764025898/) | 86.41% | 97.24% |
| [208. 实现 Trie (前缀树)](208/README.md) | 中等 | 算法 | [Python 3](208/main.py) · [C++](208/solution.cpp) · [Java](208/Solution.java) | [官网通过](https://leetcode.cn/problems/implement-trie-prefix-tree/submissions/764029129/) | 97.81% | 92.86% |
| [209. 长度最小的子数组](209/README.md) | 中等 | 算法 | [Python 3](209/main.py) · [C++](209/solution.cpp) · [Java](209/Solution.java) | [官网通过](https://leetcode.cn/problems/minimum-size-subarray-sum/submissions/764039657/) | 73.57% | 12.61% |
| [210. 课程表 II](210/README.md) | 中等 | 算法 | [Python 3](210/alternative.py) · [C++](210/solution.cpp) · [Java](210/Solution.java) | [官网通过](https://leetcode.cn/problems/course-schedule-ii/submissions/764158849/) | 75.52% | 94.85% |
| [211. 添加与搜索单词 - 数据结构设计](211/README.md) | 中等 | 算法 | [Python 3](211/main.py) · [C++](211/solution.cpp) · [Java](211/Solution.java) | [官网通过](https://leetcode.cn/problems/design-add-and-search-words-data-structure/submissions/764042289/) | 76.61% | 87.03% |
| [212. 单词搜索 II](212/README.md) | 困难 | 算法 | [Python 3](212/main.py) · [C++](212/solution.cpp) · [Java](212/Solution.java) | [官网通过](https://leetcode.cn/problems/word-search-ii/submissions/764039756/) | 98.02% | 97.58% |
| [213. 打家劫舍 II](213/README.md) | 中等 | 算法 | [Python 3](213/main.py) · [C++](213/solution.cpp) · [Java](213/Solution.java) | [官网通过](https://leetcode.cn/problems/house-robber-ii/submissions/764039816/) | 100.00% | 54.42% |
| [214. 最短回文串](214/README.md) | 困难 | 算法 | [Python 3](214/main.py) · [C++](214/solution.cpp) · [Java](214/Solution.java) | [官网通过](https://leetcode.cn/problems/shortest-palindrome/submissions/764042338/) | 86.78% | 24.67% |
| [215. 数组中的第K个最大元素](215/README.md) | 中等 | 算法 | [Python 3](215/main.py) · [C++](215/solution.cpp) · [Java](215/Solution.java) | [官网通过](https://leetcode.cn/problems/kth-largest-element-in-an-array/submissions/764026040/) | 99.88% | 26.13% |
| [216. 组合总和 III](216/README.md) | 中等 | 算法 | [Python 3](216/main.py) · [C++](216/solution.cpp) · [Java](216/Solution.java) | [官网通过](https://leetcode.cn/problems/combination-sum-iii/submissions/764042401/) | 100.00% | 54.80% |
| [217. 存在重复元素](217/README.md) | 简单 | 算法 | [Python 3](217/main.py) · [C++](217/solution.cpp) · [Java](217/Solution.java) | [官网通过](https://leetcode.cn/problems/contains-duplicate/submissions/764042456/) | 93.85% | 41.95% |
| [218. 天际线问题](218/README.md) | 困难 | 算法 | [Python 3](218/alternative.py) · [C++](218/solution.cpp) · [Java](218/Solution.java) | [官网通过](https://leetcode.cn/problems/the-skyline-problem/submissions/764158913/) | 94.21% | 95.79% |
| [219. 存在重复元素 II](219/README.md) | 简单 | 算法 | [Python 3](219/main.py) · [C++](219/solution.cpp) · [Java](219/Solution.java) | [官网通过](https://leetcode.cn/problems/contains-duplicate-ii/submissions/764042565/) | 51.26% | 82.73% |
| [220. 存在重复元素 III](220/README.md) | 困难 | 算法 | [Python 3](220/alternative.py) · [C++](220/solution.cpp) · [Java](220/Solution.java) | [官网通过](https://leetcode.cn/problems/contains-duplicate-iii/submissions/764145240/) | 100.00% | 5.03% |
| [221. 最大正方形](221/README.md) | 中等 | 算法 | [Python 3](221/main.py) · [C++](221/solution.cpp) · [Java](221/Solution.java) | [官网通过](https://leetcode.cn/problems/maximal-square/submissions/764042623/) | 99.40% | 15.74% |
| [222. 完全二叉树的节点个数](222/README.md) | 中等 | 算法 | [Python 3](222/main.py) · [C++](222/solution.cpp) · [Java](222/Solution.java) | [官网通过](https://leetcode.cn/problems/count-complete-tree-nodes/submissions/764042683/) | 100.00% | 63.40% |
| [223. 矩形面积](223/README.md) | 中等 | 算法 | [Python 3](223/alternative.py) · [C++](223/solution.cpp) · [Java](223/Solution.java) | [官网通过](https://leetcode.cn/problems/rectangle-area/submissions/764145293/) | 49.61% | 97.29% |
| [224. 基本计算器](224/README.md) | 困难 | 算法 | [Python 3](224/main.py) · [C++](224/solution.cpp) · [Java](224/Solution.java) | [官网通过](https://leetcode.cn/problems/basic-calculator/submissions/764042801/) | 96.53% | 96.08% |
| [225. 用队列实现栈](225/README.md) | 简单 | 算法 | [Python 3](225/main.py) · [C++](225/solution.cpp) · [Java](225/Solution.java) | [官网通过](https://leetcode.cn/problems/implement-stack-using-queues/submissions/764042851/) | 100.00% | 5.48% |
| [226. 翻转二叉树](226/README.md) | 简单 | 算法 | [Python 3](226/main.py) · [C++](226/solution.cpp) · [Java](226/Solution.java) | [官网通过](https://leetcode.cn/problems/invert-binary-tree/submissions/764028448/) | 100.00% | 20.36% |
| [227. 基本计算器 II](227/README.md) | 中等 | 算法 | [Python 3](227/main.py) · [C++](227/solution.cpp) · [Java](227/Solution.java) | [官网通过](https://leetcode.cn/problems/basic-calculator-ii/submissions/764042905/) | 85.57% | 92.72% |
| [228. 汇总区间](228/README.md) | 简单 | 算法 | [Python 3](228/main.py) · [C++](228/solution.cpp) · [Java](228/Solution.java) | [官网通过](https://leetcode.cn/problems/summary-ranges/submissions/764042964/) | 100.00% | 14.31% |
| [229. 多数元素 II](229/README.md) | 中等 | 算法 | [Python 3](229/main.py) · [C++](229/solution.cpp) · [Java](229/Solution.java) | [官网通过](https://leetcode.cn/problems/majority-element-ii/submissions/764043016/) | 77.84% | 90.72% |
| [230. 二叉搜索树中第 K 小的元素](230/README.md) | 中等 | 算法 | [Python 3](230/main.py) · [C++](230/solution.cpp) · [Java](230/Solution.java) | [官网通过](https://leetcode.cn/problems/kth-smallest-element-in-a-bst/submissions/764028712/) | 100.00% | 11.13% |
| [231. 2 的幂](231/README.md) | 简单 | 算法 | [Python 3](231/alternative.py) · [C++](231/solution.cpp) · [Java](231/Solution.java) | [官网通过](https://leetcode.cn/problems/power-of-two/submissions/764145368/) | 100.00% | 46.15% |
| [232. 用栈实现队列](232/README.md) | 简单 | 算法 | [Python 3](232/main.py) · [C++](232/solution.cpp) · [Java](232/Solution.java) | [官网通过](https://leetcode.cn/problems/implement-queue-using-stacks/submissions/764043127/) | 100.00% | 17.52% |
| [233. 数字 1 的个数](233/README.md) | 困难 | 算法 | [Python 3](233/main.py) · [C++](233/solution.cpp) · [Java](233/Solution.java) | [官网通过](https://leetcode.cn/problems/number-of-digit-one/submissions/764039938/) | 100.00% | 56.16% |
| [234. 回文链表](234/README.md) | 简单 | 算法 | [Python 3](234/main.py) · [C++](234/solution.cpp) · [Java](234/Solution.java) | [官网通过](https://leetcode.cn/problems/palindrome-linked-list/submissions/764027848/) | 71.78% | 10.10% |
| [235. 二叉搜索树的最近公共祖先](235/README.md) | 中等 | 算法 | [Python 3](235/main.py) · [C++](235/solution.cpp) · [Java](235/Solution.java) | [官网通过](https://leetcode.cn/problems/lowest-common-ancestor-of-a-binary-search-tree/submissions/764040005/) | 72.10% | 93.00% |
| [236. 二叉树的最近公共祖先](236/README.md) | 中等 | 算法 | [Python 3](236/main.py) · [C++](236/solution.cpp) · [Java](236/Solution.java) | [官网通过](https://leetcode.cn/problems/lowest-common-ancestor-of-a-binary-tree/submissions/764028980/) | 54.41% | 98.23% |
| [237. 删除链表中的节点](237/README.md) | 中等 | 算法 | [Python 3](237/alternative.py) · [C++](237/solution.cpp) · [Java](237/Solution.java) | [官网通过](https://leetcode.cn/problems/delete-node-in-a-linked-list/submissions/764145448/) | 62.28% | 57.86% |
| [238. 除了自身以外数组的乘积](238/README.md) | 中等 | 算法 | [Python 3](238/main.py) · [C++](238/solution.cpp) · [Java](238/Solution.java) | [官网通过](https://leetcode.cn/problems/product-of-array-except-self/submissions/764027537/) | 74.50% | 69.79% |
| [239. 滑动窗口最大值](239/README.md) | 困难 | 算法 | [Python 3](239/alternative.py) · [C++](239/solution.cpp) · [Java](239/Solution.java) | [官网通过](https://leetcode.cn/problems/sliding-window-maximum/submissions/764032574/) | 87.43% | 64.08% |
| [240. 搜索二维矩阵 II](240/README.md) | 中等 | 算法 | [Python 3](240/alternative.py) · [C++](240/solution.cpp) · [Java](240/Solution.java) | [官网通过](https://leetcode.cn/problems/search-a-2d-matrix-ii/submissions/764032625/) | 41.86% | 75.23% |
| [241. 为运算表达式设计优先级](241/README.md) | 中等 | 算法 | [Python 3](241/main.py) · [C++](241/solution.cpp) · [Java](241/Solution.java) | [官网通过](https://leetcode.cn/problems/different-ways-to-add-parentheses/submissions/764040111/) | 100.00% | 48.31% |
| [242. 有效的字母异位词](242/README.md) | 简单 | 算法 | [Python 3](242/main.py) · [C++](242/solution.cpp) · [Java](242/Solution.java) | [官网通过](https://leetcode.cn/problems/valid-anagram/submissions/764040168/) | 95.13% | 59.71% |
| [243. 最短单词距离](243/README.md) | 简单 | 算法 | [Python 3](243/solution.py) · [C++](243/solution.cpp) · [Java](243/Solution.java) | 会员 · 本地 | — | — |
| [244. 最短单词距离 II](244/README.md) | 中等 | 算法 | [Python 3](244/solution.py) · [C++](244/solution.cpp) · [Java](244/Solution.java) | 会员 · 本地 | — | — |
| [245. 最短单词距离 III](245/README.md) | 中等 | 算法 | [Python 3](245/solution.py) · [C++](245/solution.cpp) · [Java](245/Solution.java) | 会员 · 本地 | — | — |
| [246. 中心对称数](246/README.md) | 简单 | 算法 | [Python 3](246/solution.py) · [C++](246/solution.cpp) · [Java](246/Solution.java) | 会员 · 本地 | — | — |
| [247. 中心对称数 II](247/README.md) | 中等 | 算法 | [Python 3](247/solution.py) · [C++](247/solution.cpp) · [Java](247/Solution.java) | 会员 · 本地 | — | — |
| [248. 中心对称数 III](248/README.md) | 困难 | 算法 | [Python 3](248/solution.py) · [C++](248/solution.cpp) · [Java](248/Solution.java) | 会员 · 本地 | — | — |
| [249. 移位字符串分组](249/README.md) | 中等 | 算法 | [Python 3](249/solution.py) · [C++](249/solution.cpp) · [Java](249/Solution.java) | 会员 · 本地 | — | — |
| [250. 统计同值子树](250/README.md) | 中等 | 算法 | [Python 3](250/solution.py) · [C++](250/solution.cpp) · [Java](250/Solution.java) | 会员 · 本地 | — | — |
| [251. 展开二维向量](251/README.md) | 中等 | 算法 | [Python 3](251/solution.py) · [C++](251/solution.cpp) · [Java](251/Solution.java) | 会员 · 本地 | — | — |
| [252. 会议室](252/README.md) | 简单 | 算法 | [Python 3](252/solution.py) · [C++](252/solution.cpp) · [Java](252/Solution.java) | 会员 · 本地 | — | — |
| [253. 会议室 II](253/README.md) | 中等 | 算法 | [Python 3](253/solution.py) · [C++](253/solution.cpp) · [Java](253/Solution.java) | 会员 · 本地 | — | — |
| [254. 因子的组合](254/README.md) | 中等 | 算法 | [Python 3](254/solution.py) · [C++](254/solution.cpp) · [Java](254/Solution.java) | 会员 · 本地 | — | — |
| [255. 验证二叉搜索树的前序遍历序列](255/README.md) | 中等 | 算法 | [Python 3](255/solution.py) · [C++](255/solution.cpp) · [Java](255/Solution.java) | 会员 · 本地 | — | — |
| [256. 粉刷房子](256/README.md) | 中等 | 算法 | [Python 3](256/solution.py) · [C++](256/solution.cpp) · [Java](256/Solution.java) | 会员 · 本地 | — | — |
| [257. 二叉树的所有路径](257/README.md) | 简单 | 算法 | [Python 3](257/main.py) · [C++](257/solution.cpp) · [Java](257/Solution.java) | [官网通过](https://leetcode.cn/problems/binary-tree-paths/submissions/764043181/) | 100.00% | 34.65% |
| [258. 各位相加](258/README.md) | 简单 | 算法 | [Python 3](258/main.py) · [C++](258/solution.cpp) · [Java](258/Solution.java) | [官网通过](https://leetcode.cn/problems/add-digits/submissions/764043235/) | 100.00% | 44.10% |
| [259. 较小的三数之和](259/README.md) | 中等 | 算法 | [Python 3](259/solution.py) · [C++](259/solution.cpp) · [Java](259/Solution.java) | 会员 · 本地 | — | — |
| [260. 只出现一次的数字 III](260/README.md) | 中等 | 算法 | [Python 3](260/main.py) · [C++](260/solution.cpp) · [Java](260/Solution.java) | [官网通过](https://leetcode.cn/problems/single-number-iii/submissions/764043288/) | 80.99% | 60.00% |
| [261. 以图判树](261/README.md) | 中等 | 算法 | [Python 3](261/solution.py) · [C++](261/solution.cpp) · [Java](261/Solution.java) | 会员 · 本地 | — | — |
| [262. 行程和用户](262/README.md) | 困难 | 数据库 | [PostgreSQL](262/solution.sql) · [Pandas](262/pandas_answer.py) | [官网通过](https://leetcode.cn/problems/trips-and-users/submissions/764163959/) | 34.09% | 100.00% |
| [263. 丑数](263/README.md) | 简单 | 算法 | [Python 3](263/alternative.py) · [C++](263/solution.cpp) · [Java](263/Solution.java) | [官网通过](https://leetcode.cn/problems/ugly-number/submissions/764145539/) | 100.00% | 50.48% |
| [264. 丑数 II](264/README.md) | 中等 | 算法 | [Python 3](264/alternative.py) · [C++](264/solution.cpp) · [Java](264/Solution.java) | [官网通过](https://leetcode.cn/problems/ugly-number-ii/submissions/764145596/) | 99.04% | 63.56% |
| [265. 粉刷房子 II](265/README.md) | 困难 | 算法 | [Python 3](265/solution.py) · [C++](265/solution.cpp) · [Java](265/Solution.java) | 会员 · 本地 | — | — |
| [266. 回文排列](266/README.md) | 简单 | 算法 | [Python 3](266/solution.py) · [C++](266/solution.cpp) · [Java](266/Solution.java) | 会员 · 本地 | — | — |
| [267. 回文排列 II](267/README.md) | 中等 | 算法 | [Python 3](267/solution.py) · [C++](267/solution.cpp) · [Java](267/Solution.java) | 会员 · 本地 | — | — |
| [268. 丢失的数字](268/README.md) | 简单 | 算法 | [Python 3](268/main.py) · [C++](268/solution.cpp) · [Java](268/Solution.java) | [官网通过](https://leetcode.cn/problems/missing-number/submissions/764043392/) | 72.40% | 79.52% |
| [269. 火星词典](269/README.md) | 困难 | 算法 | [Python 3](269/solution.py) · [C++](269/solution.cpp) · [Java](269/Solution.java) | 会员 · 本地 | — | — |
| [270. 最接近的二叉搜索树值](270/README.md) | 简单 | 算法 | [Python 3](270/solution.py) · [C++](270/solution.cpp) · [Java](270/Solution.java) | 会员 · 本地 | — | — |
| [271. 字符串的编码与解码](271/README.md) | 中等 | 算法 | [Python 3](271/solution.py) · [C++](271/solution.cpp) · [Java](271/Solution.java) | 会员 · 本地 | — | — |
| [272. 最接近的二叉搜索树值 II](272/README.md) | 困难 | 算法 | [Python 3](272/solution.py) · [C++](272/solution.cpp) · [Java](272/Solution.java) | 会员 · 本地 | — | — |
| [273. 整数转换英文表示](273/README.md) | 困难 | 算法 | [Python 3](273/alternative.py) · [C++](273/solution.cpp) · [Java](273/Solution.java) | [官网通过](https://leetcode.cn/problems/integer-to-english-words/submissions/764145654/) | 100.00% | 59.77% |
| [274. H 指数](274/README.md) | 中等 | 算法 | [Python 3](274/main.py) · [C++](274/solution.cpp) · [Java](274/Solution.java) | [官网通过](https://leetcode.cn/problems/h-index/submissions/764043510/) | 100.00% | 39.84% |
| [275. H 指数 II](275/README.md) | 中等 | 算法 | [Python 3](275/main.py) · [C++](275/solution.cpp) · [Java](275/Solution.java) | [官网通过](https://leetcode.cn/problems/h-index-ii/submissions/764043569/) | 100.00% | 21.08% |
| [276. 栅栏涂色](276/README.md) | 中等 | 算法 | [Python 3](276/solution.py) · [C++](276/solution.cpp) · [Java](276/Solution.java) | 会员 · 本地 | — | — |
| [277. 搜寻名人](277/README.md) | 中等 | 算法 | [Python 3](277/solution.py) · [C++](277/solution.cpp) · [Java](277/Solution.java) | 会员 · 本地 | — | — |
| [278. 第一个错误的版本](278/README.md) | 简单 | 算法 | [Python 3](278/main.py) · [C++](278/solution.cpp) · [Java](278/Solution.java) | [官网通过](https://leetcode.cn/problems/first-bad-version/submissions/764040268/) | 77.95% | 97.61% |
| [279. 完全平方数](279/README.md) | 中等 | 算法 | [Python 3](279/main.py) · [C++](279/solution.cpp) · [Java](279/Solution.java) | [官网通过](https://leetcode.cn/problems/perfect-squares/submissions/764030502/) | 100.00% | 52.91% |
| [280. 摆动排序](280/README.md) | 中等 | 算法 | [Python 3](280/solution.py) · [C++](280/solution.cpp) · [Java](280/Solution.java) | 会员 · 本地 | — | — |
| [281. 锯齿迭代器](281/README.md) | 中等 | 算法 | [Python 3](281/solution.py) · [C++](281/solution.cpp) · [Java](281/Solution.java) | 会员 · 本地 | — | — |
| [282. 给表达式添加运算符](282/README.md) | 困难 | 算法 | [Python 3](282/alternative.py) · [C++](282/solution.cpp) · [Java](282/Solution.java) | [官网通过](https://leetcode.cn/problems/expression-add-operators/submissions/764145720/) | 100.00% | 88.57% |
| [283. 移动零](283/README.md) | 简单 | 算法 | [Python 3](283/alternative.py) · [C++](283/solution.cpp) · [Java](283/Solution.java) | [官网通过](https://leetcode.cn/problems/move-zeroes/submissions/764032672/) | 87.39% | 79.14% |
| [284. 窥视迭代器](284/README.md) | 中等 | 算法 | [Python 3](284/main.py) · [C++](284/solution.cpp) · [Java](284/Solution.java) | [官网通过](https://leetcode.cn/problems/peeking-iterator/submissions/764040390/) | 72.15% | 60.76% |
| [285. 二叉搜索树中的中序后继](285/README.md) | 中等 | 算法 | [Python 3](285/solution.py) · [C++](285/solution.cpp) · [Java](285/Solution.java) | 会员 · 本地 | — | — |
| [286. 墙与门](286/README.md) | 中等 | 算法 | [Python 3](286/solution.py) · [C++](286/solution.cpp) · [Java](286/Solution.java) | 会员 · 本地 | — | — |
| [287. 寻找重复数](287/README.md) | 中等 | 算法 | [Python 3](287/main.py) · [C++](287/solution.cpp) · [Java](287/Solution.java) | [官网通过](https://leetcode.cn/problems/find-the-duplicate-number/submissions/764031328/) | 60.35% | 68.34% |
| [288. 单词的唯一缩写](288/README.md) | 中等 | 算法 | [Python 3](288/solution.py) · [C++](288/solution.cpp) · [Java](288/Solution.java) | 会员 · 本地 | — | — |
| [289. 生命游戏](289/README.md) | 中等 | 算法 | [Python 3](289/main.py) · [C++](289/solution.cpp) · [Java](289/Solution.java) | [官网通过](https://leetcode.cn/problems/game-of-life/submissions/764043631/) | 100.00% | 56.20% |
| [290. 单词规律](290/README.md) | 简单 | 算法 | [Python 3](290/main.py) · [C++](290/solution.cpp) · [Java](290/Solution.java) | [官网通过](https://leetcode.cn/problems/word-pattern/submissions/764043691/) | 100.00% | 100.00% |
| [291. 单词规律 II](291/README.md) | 中等 | 算法 | [Python 3](291/solution.py) · [C++](291/solution.cpp) · [Java](291/Solution.java) | 会员 · 本地 | — | — |
| [292. Nim 游戏](292/README.md) | 简单 | 算法 | [Python 3](292/main.py) · [C++](292/solution.cpp) · [Java](292/Solution.java) | [官网通过](https://leetcode.cn/problems/nim-game/submissions/764043747/) | 100.00% | 19.89% |
| [293. 翻转游戏](293/README.md) | 简单 | 算法 | [Python 3](293/solution.py) · [C++](293/solution.cpp) · [Java](293/Solution.java) | 会员 · 本地 | — | — |
| [294. 翻转游戏 II](294/README.md) | 中等 | 算法 | [Python 3](294/solution.py) · [C++](294/solution.cpp) · [Java](294/Solution.java) | 会员 · 本地 | — | — |
| [295. 数据流的中位数](295/README.md) | 困难 | 算法 | [Python 3](295/main.py) · [C++](295/solution.cpp) · [Java](295/Solution.java) | [官网通过](https://leetcode.cn/problems/find-median-from-data-stream/submissions/764030133/) | 93.43% | 15.96% |
| [296. 最佳的碰头地点](296/README.md) | 困难 | 算法 | [Python 3](296/solution.py) · [C++](296/solution.cpp) · [Java](296/Solution.java) | 会员 · 本地 | — | — |
| [297. 二叉树的序列化与反序列化](297/README.md) | 困难 | 算法 | [Python 3](297/main.py) · [C++](297/solution.cpp) · [Java](297/Solution.java) | [官网通过](https://leetcode.cn/problems/serialize-and-deserialize-binary-tree/submissions/764040450/) | 78.21% | 86.84% |
| [298. 二叉树最长连续序列](298/README.md) | 中等 | 算法 | [Python 3](298/solution.py) · [C++](298/solution.cpp) · [Java](298/Solution.java) | 会员 · 本地 | — | — |
| [299. 猜数字游戏](299/README.md) | 中等 | 算法 | [Python 3](299/main.py) · [C++](299/solution.cpp) · [Java](299/Solution.java) | [官网通过](https://leetcode.cn/problems/bulls-and-cows/submissions/764043813/) | 96.37% | 15.03% |
| [300. 最长递增子序列](300/README.md) | 中等 | 算法 | [Python 3](300/main.py) · [C++](300/solution.cpp) · [Java](300/Solution.java) | [官网通过](https://leetcode.cn/problems/longest-increasing-subsequence/submissions/764030679/) | 92.53% | 58.53% |

</div>

<a id="range-301"></a>

## 第 301–400 题

<div align="center">

| 题目 | 难度 | 类别 | 源码 | 主语言验证 | 时间击败 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [301. 删除无效的括号](301/README.md) | 困难 | 算法 | [Python 3](301/main.py) · [C++](301/solution.cpp) · [Java](301/Solution.java) | [官网通过](https://leetcode.cn/problems/remove-invalid-parentheses/submissions/764043869/) | 100.00% | 98.32% |
| [302. 包含全部黑色像素的最小矩形](302/README.md) | 困难 | 算法 | [Python 3](302/solution.py) · [C++](302/solution.cpp) · [Java](302/Solution.java) | 会员 · 本地 | — | — |
| [303. 区域和检索 - 数组不可变](303/README.md) | 简单 | 算法 | [Python 3](303/alternative.py) · [C++](303/solution.cpp) · [Java](303/Solution.java) | [官网通过](https://leetcode.cn/problems/range-sum-query-immutable/submissions/764158970/) | 74.87% | 64.62% |
| [304. 二维区域和检索 - 矩阵不可变](304/README.md) | 中等 | 算法 | [Python 3](304/main.py) · [C++](304/solution.cpp) · [Java](304/Solution.java) | [官网通过](https://leetcode.cn/problems/range-sum-query-2d-immutable/submissions/764040497/) | 98.12% | 36.93% |
| [305. 岛屿数量 II](305/README.md) | 困难 | 算法 | [Python 3](305/solution.py) · [C++](305/solution.cpp) · [Java](305/Solution.java) | 会员 · 本地 | — | — |
| [306. 累加数](306/README.md) | 中等 | 算法 | [Python 3](306/main.py) · [C++](306/solution.cpp) · [Java](306/Solution.java) | [官网通过](https://leetcode.cn/problems/additive-number/submissions/764044008/) | 100.00% | 100.00% |
| [307. 区域和检索 - 数组可修改](307/README.md) | 中等 | 算法 | [Python 3](307/main.py) · [C++](307/solution.cpp) · [Java](307/Solution.java) | [官网通过](https://leetcode.cn/problems/range-sum-query-mutable/submissions/764044054/) | 90.67% | 73.60% |
| [308. 二维区域和检索 - 矩阵可修改](308/README.md) | 中等 | 算法 | [Python 3](308/solution.py) · [C++](308/solution.cpp) · [Java](308/Solution.java) | 会员 · 本地 | — | — |
| [309. 买卖股票的最佳时机含冷冻期](309/README.md) | 中等 | 算法 | [Python 3](309/main.py) · [C++](309/solution.cpp) · [Java](309/Solution.java) | [官网通过](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-with-cooldown/submissions/764044109/) | 100.00% | 95.34% |
| [310. 最小高度树](310/README.md) | 中等 | 算法 | [Python 3](310/main.py) · [C++](310/solution.cpp) · [Java](310/Solution.java) | [官网通过](https://leetcode.cn/problems/minimum-height-trees/submissions/764044177/) | 96.09% | 94.46% |
| [311. 稀疏矩阵的乘法](311/README.md) | 中等 | 算法 | [Python 3](311/solution.py) · [C++](311/solution.cpp) · [Java](311/Solution.java) | 会员 · 本地 | — | — |
| [312. 戳气球](312/README.md) | 困难 | 算法 | [Python 3](312/main.py) · [C++](312/solution.cpp) · [Java](312/Solution.java) | [官网通过](https://leetcode.cn/problems/burst-balloons/submissions/764044254/) | 99.52% | 61.99% |
| [313. 超级丑数](313/README.md) | 中等 | 算法 | [Python 3](313/alternative.py) · [C++](313/solution.cpp) · [Java](313/Solution.java) | [官网通过](https://leetcode.cn/problems/super-ugly-number/submissions/764159049/) | 84.38% | 65.00% |
| [314. 二叉树的垂直遍历](314/README.md) | 中等 | 算法 | [Python 3](314/solution.py) · [C++](314/solution.cpp) · [Java](314/Solution.java) | 会员 · 本地 | — | — |
| [315. 计算右侧小于当前元素的个数](315/README.md) | 困难 | 算法 | [Python 3](315/main.py) · [C++](315/solution.cpp) · [Java](315/Solution.java) | [官网通过](https://leetcode.cn/problems/count-of-smaller-numbers-after-self/submissions/764044360/) | 97.49% | 81.82% |
| [316. 去除重复字母](316/README.md) | 中等 | 算法 | [Python 3](316/main.py) · [C++](316/solution.cpp) · [Java](316/Solution.java) | [官网通过](https://leetcode.cn/problems/remove-duplicate-letters/submissions/764044412/) | 90.53% | 62.23% |
| [317. 离建筑物最近的距离](317/README.md) | 困难 | 算法 | [Python 3](317/solution.py) · [C++](317/solution.cpp) · [Java](317/Solution.java) | 会员 · 本地 | — | — |
| [318. 最大单词长度乘积](318/README.md) | 中等 | 算法 | [Python 3](318/main.py) · [C++](318/solution.cpp) · [Java](318/Solution.java) | [官网通过](https://leetcode.cn/problems/maximum-product-of-word-lengths/submissions/764040562/) | 99.24% | 90.84% |
| [319. 灯泡开关](319/README.md) | 中等 | 算法 | [Python 3](319/main.py) · [C++](319/solution.cpp) · [Java](319/Solution.java) | [官网通过](https://leetcode.cn/problems/bulb-switcher/submissions/764044474/) | 100.00% | 33.77% |
| [320. 列举单词的全部缩写](320/README.md) | 中等 | 算法 | [Python 3](320/solution.py) · [C++](320/solution.cpp) · [Java](320/Solution.java) | 会员 · 本地 | — | — |
| [321. 拼接最大数](321/README.md) | 困难 | 算法 | [Python 3](321/main.py) · [C++](321/solution.cpp) · [Java](321/Solution.java) | [官网通过](https://leetcode.cn/problems/create-maximum-number/submissions/764044535/) | 98.60% | 38.46% |
| [322. 零钱兑换](322/README.md) | 中等 | 算法 | [Python 3](322/main.py) · [C++](322/solution.cpp) · [Java](322/Solution.java) | [官网通过](https://leetcode.cn/problems/coin-change/submissions/764030556/) | 99.29% | 68.04% |
| [323. 无向图中连通分量的数目](323/README.md) | 中等 | 算法 | [Python 3](323/solution.py) · [C++](323/solution.cpp) · [Java](323/Solution.java) | 会员 · 本地 | — | — |
| [324. 摆动排序 II](324/README.md) | 中等 | 算法 | [Python 3](324/alternative.py) · [C++](324/solution.cpp) · [Java](324/Solution.java) | [官网通过](https://leetcode.cn/problems/wiggle-sort-ii/submissions/764145803/) | 92.90% | 75.48% |
| [325. 和等于 k 的最长子数组长度](325/README.md) | 中等 | 算法 | [Python 3](325/solution.py) · [C++](325/solution.cpp) · [Java](325/Solution.java) | 会员 · 本地 | — | — |
| [326. 3 的幂](326/README.md) | 简单 | 算法 | [Python 3](326/main.py) · [C++](326/solution.cpp) · [Java](326/Solution.java) | [官网通过](https://leetcode.cn/problems/power-of-three/submissions/764044631/) | 79.86% | 81.12% |
| [327. 区间和的个数](327/README.md) | 困难 | 算法 | [Python 3](327/main.py) · [C++](327/solution.cpp) · [Java](327/Solution.java) | [官网通过](https://leetcode.cn/problems/count-of-range-sum/submissions/764044681/) | 88.46% | 57.05% |
| [328. 奇偶链表](328/README.md) | 中等 | 算法 | [Python 3](328/main.py) · [C++](328/solution.cpp) · [Java](328/Solution.java) | [官网通过](https://leetcode.cn/problems/odd-even-linked-list/submissions/764044749/) | 28.46% | 84.93% |
| [329. 矩阵中的最长递增路径](329/README.md) | 困难 | 算法 | [Python 3](329/alternative.py) · [C++](329/solution.cpp) · [Java](329/Solution.java) | [官网通过](https://leetcode.cn/problems/longest-increasing-path-in-a-matrix/submissions/764145949/) | 99.68% | 99.19% |
| [330. 按要求补齐数组](330/README.md) | 困难 | 算法 | [Python 3](330/alternative.py) · [C++](330/solution.cpp) · [Java](330/Solution.java) | [官网通过](https://leetcode.cn/problems/patching-array/submissions/764146019/) | 100.00% | 61.97% |
| [331. 验证二叉树的前序序列化](331/README.md) | 中等 | 算法 | [Python 3](331/main.py) · [C++](331/solution.cpp) · [Java](331/Solution.java) | [官网通过](https://leetcode.cn/problems/verify-preorder-serialization-of-a-binary-tree/submissions/764044870/) | 100.00% | 82.94% |
| [332. 重新安排行程](332/README.md) | 困难 | 算法 | [Python 3](332/alternative.py) · [C++](332/solution.cpp) · [Java](332/Solution.java) | [官网通过](https://leetcode.cn/problems/reconstruct-itinerary/submissions/764146100/) | 74.68% | 46.43% |
| [333. 最大二叉搜索子树](333/README.md) | 中等 | 算法 | [Python 3](333/solution.py) · [C++](333/solution.cpp) · [Java](333/Solution.java) | 会员 · 本地 | — | — |
| [334. 递增的三元子序列](334/README.md) | 中等 | 算法 | [Python 3](334/main.py) · [C++](334/solution.cpp) · [Java](334/Solution.java) | [官网通过](https://leetcode.cn/problems/increasing-triplet-subsequence/submissions/764044983/) | 91.73% | 72.74% |
| [335. 路径交叉](335/README.md) | 困难 | 算法 | [Python 3](335/alternative.py) · [C++](335/solution.cpp) · [Java](335/Solution.java) | [官网通过](https://leetcode.cn/problems/self-crossing/submissions/764159124/) | 90.54% | 66.22% |
| [336. 回文对](336/README.md) | 困难 | 算法 | [Python 3](336/main.py) · [C++](336/solution.cpp) · [Java](336/Solution.java) | [官网通过](https://leetcode.cn/problems/palindrome-pairs/submissions/764045101/) | 98.31% | 42.37% |
| [337. 打家劫舍 III](337/README.md) | 中等 | 算法 | [Python 3](337/main.py) · [C++](337/solution.cpp) · [Java](337/Solution.java) | [官网通过](https://leetcode.cn/problems/house-robber-iii/submissions/764045165/) | 36.04% | 74.59% |
| [338. 比特位计数](338/README.md) | 简单 | 算法 | [Python 3](338/main.py) · [C++](338/solution.cpp) · [Java](338/Solution.java) | [官网通过](https://leetcode.cn/problems/counting-bits/submissions/764040941/) | 99.17% | 25.43% |
| [339. 嵌套列表加权和](339/README.md) | 中等 | 算法 | [Python 3](339/solution.py) · [C++](339/solution.cpp) · [Java](339/Solution.java) | 会员 · 本地 | — | — |
| [340. 至多包含 K 个不同字符的最长子串](340/README.md) | 中等 | 算法 | [Python 3](340/solution.py) · [C++](340/solution.cpp) · [Java](340/Solution.java) | 会员 · 本地 | — | — |
| [341. 扁平化嵌套列表迭代器](341/README.md) | 中等 | 算法 | [Python 3](341/alternative.py) · [C++](341/solution.cpp) · [Java](341/Solution.java) | [官网通过](https://leetcode.cn/problems/flatten-nested-list-iterator/submissions/764146235/) | 76.99% | 61.06% |
| [342. 4的幂](342/README.md) | 简单 | 算法 | [Python 3](342/main.py) · [C++](342/solution.cpp) · [Java](342/Solution.java) | [官网通过](https://leetcode.cn/problems/power-of-four/submissions/764045282/) | 100.00% | 84.29% |
| [343. 整数拆分](343/README.md) | 中等 | 算法 | [Python 3](343/main.py) · [C++](343/solution.cpp) · [Java](343/Solution.java) | [官网通过](https://leetcode.cn/problems/integer-break/submissions/764045335/) | 100.00% | 41.81% |
| [344. 反转字符串](344/README.md) | 简单 | 算法 | [Python 3](344/main.py) · [C++](344/solution.cpp) · [Java](344/Solution.java) | [官网通过](https://leetcode.cn/problems/reverse-string/submissions/764045394/) | 100.00% | 5.04% |
| [345. 反转字符串中的元音字母](345/README.md) | 简单 | 算法 | [Python 3](345/main.py) · [C++](345/solution.cpp) · [Java](345/Solution.java) | [官网通过](https://leetcode.cn/problems/reverse-vowels-of-a-string/submissions/764045462/) | 91.30% | 75.09% |
| [346. 数据流中的移动平均值](346/README.md) | 简单 | 算法 | [Python 3](346/solution.py) · [C++](346/solution.cpp) · [Java](346/Solution.java) | 会员 · 本地 | — | — |
| [347. 前 K 个高频元素](347/README.md) | 中等 | 算法 | [Python 3](347/main.py) · [C++](347/solution.cpp) · [Java](347/Solution.java) | [官网通过](https://leetcode.cn/problems/top-k-frequent-elements/submissions/764030078/) | 85.75% | 91.67% |
| [348. 设计井字棋](348/README.md) | 中等 | 算法 | [Python 3](348/solution.py) · [C++](348/solution.cpp) · [Java](348/Solution.java) | 会员 · 本地 | — | — |
| [349. 两个数组的交集](349/README.md) | 简单 | 算法 | [Python 3](349/alternative.py) · [C++](349/solution.cpp) · [Java](349/Solution.java) | [官网通过](https://leetcode.cn/problems/intersection-of-two-arrays/submissions/764146314/) | 37.36% | 83.52% |
| [350. 两个数组的交集 II](350/README.md) | 简单 | 算法 | [Python 3](350/main.py) · [C++](350/solution.cpp) · [Java](350/Solution.java) | [官网通过](https://leetcode.cn/problems/intersection-of-two-arrays-ii/submissions/764045571/) | 100.00% | 85.50% |
| [351. 安卓系统手势解锁](351/README.md) | 中等 | 算法 | [Python 3](351/solution.py) · [C++](351/solution.cpp) · [Java](351/Solution.java) | 会员 · 本地 | — | — |
| [352. 将数据流变为多个不相交区间](352/README.md) | 困难 | 算法 | [Python 3](352/main.py) · [C++](352/solution.cpp) · [Java](352/Solution.java) | [官网通过](https://leetcode.cn/problems/data-stream-as-disjoint-intervals/submissions/764045622/) | 100.00% | 81.54% |
| [353. 贪吃蛇](353/README.md) | 中等 | 算法 | [Python 3](353/solution.py) · [C++](353/solution.cpp) · [Java](353/Solution.java) | 会员 · 本地 | — | — |
| [354. 俄罗斯套娃信封问题](354/README.md) | 困难 | 算法 | [Python 3](354/main.py) · [C++](354/solution.cpp) · [Java](354/Solution.java) | [官网通过](https://leetcode.cn/problems/russian-doll-envelopes/submissions/764045690/) | 87.37% | 33.43% |
| [355. 设计推特](355/README.md) | 中等 | 算法 | [Python 3](355/alternative.py) · [C++](355/solution.cpp) · [Java](355/Solution.java) | [官网通过](https://leetcode.cn/problems/design-twitter/submissions/764146386/) | 48.10% | 97.14% |
| [356. 直线镜像](356/README.md) | 中等 | 算法 | [Python 3](356/solution.py) · [C++](356/solution.cpp) · [Java](356/Solution.java) | 会员 · 本地 | — | — |
| [357. 统计各位数字都不同的数字个数](357/README.md) | 中等 | 算法 | [Python 3](357/main.py) · [C++](357/solution.cpp) · [Java](357/Solution.java) | [官网通过](https://leetcode.cn/problems/count-numbers-with-unique-digits/submissions/764045805/) | 100.00% | 19.49% |
| [358. K 距离间隔重排字符串](358/README.md) | 困难 | 算法 | [Python 3](358/solution.py) · [C++](358/solution.cpp) · [Java](358/Solution.java) | 会员 · 本地 | — | — |
| [359. 日志速率限制器](359/README.md) | 简单 | 算法 | [Python 3](359/solution.py) · [C++](359/solution.cpp) · [Java](359/Solution.java) | 会员 · 本地 | — | — |
| [360. 有序转化数组](360/README.md) | 中等 | 算法 | [Python 3](360/solution.py) · [C++](360/solution.cpp) · [Java](360/Solution.java) | 会员 · 本地 | — | — |
| [361. 轰炸敌人](361/README.md) | 中等 | 算法 | [Python 3](361/solution.py) · [C++](361/solution.cpp) · [Java](361/Solution.java) | 会员 · 本地 | — | — |
| [362. 敲击计数器](362/README.md) | 中等 | 算法 | [Python 3](362/solution.py) · [C++](362/solution.cpp) · [Java](362/Solution.java) | 会员 · 本地 | — | — |
| [363. 矩形区域不超过 K 的最大数值和](363/README.md) | 困难 | 算法 | [Python 3](363/alternative.py) · [C++](363/solution.cpp) · [Java](363/Solution.java) | [官网通过](https://leetcode.cn/problems/max-sum-of-rectangle-no-larger-than-k/submissions/764159201/) | 98.26% | 38.26% |
| [364. 嵌套列表加权和 II](364/README.md) | 中等 | 算法 | [Python 3](364/solution.py) · [C++](364/solution.cpp) · [Java](364/Solution.java) | 会员 · 本地 | — | — |
| [365. 水壶问题](365/README.md) | 中等 | 算法 | [Python 3](365/main.py) · [C++](365/solution.cpp) · [Java](365/Solution.java) | [官网通过](https://leetcode.cn/problems/water-and-jug-problem/submissions/764045920/) | 100.00% | 96.71% |
| [366. 寻找二叉树的叶子节点](366/README.md) | 中等 | 算法 | [Python 3](366/solution.py) · [C++](366/solution.cpp) · [Java](366/Solution.java) | 会员 · 本地 | — | — |
| [367. 有效的完全平方数](367/README.md) | 简单 | 算法 | [Python 3](367/main.py) · [C++](367/solution.cpp) · [Java](367/Solution.java) | [官网通过](https://leetcode.cn/problems/valid-perfect-square/submissions/764045986/) | 100.00% | 18.89% |
| [368. 最大整除子集](368/README.md) | 中等 | 算法 | [Python 3](368/main.py) · [C++](368/solution.cpp) · [Java](368/Solution.java) | [官网通过](https://leetcode.cn/problems/largest-divisible-subset/submissions/764046032/) | 34.03% | 59.69% |
| [369. 给单链表加一](369/README.md) | 中等 | 算法 | [Python 3](369/solution.py) · [C++](369/solution.cpp) · [Java](369/Solution.java) | 会员 · 本地 | — | — |
| [370. 区间加法](370/README.md) | 中等 | 算法 | [Python 3](370/solution.py) · [C++](370/solution.cpp) · [Java](370/Solution.java) | 会员 · 本地 | — | — |
| [371. 两整数之和](371/README.md) | 中等 | 算法 | [Python 3](371/main.py) · [C++](371/solution.cpp) · [Java](371/Solution.java) | [官网通过](https://leetcode.cn/problems/sum-of-two-integers/submissions/764046086/) | 100.00% | 14.89% |
| [372. 超级次方](372/README.md) | 中等 | 算法 | [Python 3](372/alternative.py) · [C++](372/solution.cpp) · [Java](372/Solution.java) | [官网通过](https://leetcode.cn/problems/super-pow/submissions/764159276/) | 99.31% | 86.81% |
| [373. 查找和最小的 K 对数字](373/README.md) | 中等 | 算法 | [Python 3](373/alternative.py) · [C++](373/solution.cpp) · [Java](373/Solution.java) | [官网通过](https://leetcode.cn/problems/find-k-pairs-with-smallest-sums/submissions/764159356/) | 94.82% | 96.15% |
| [374. 猜数字大小](374/README.md) | 简单 | 算法 | [Python 3](374/alternative.py) · [C++](374/solution.cpp) · [Java](374/Solution.java) | [官网通过](https://leetcode.cn/problems/guess-number-higher-or-lower/submissions/764146534/) | 51.49% | 62.16% |
| [375. 猜数字大小 II](375/README.md) | 中等 | 算法 | [Python 3](375/main.py) · [C++](375/solution.cpp) · [Java](375/Solution.java) | [官网通过](https://leetcode.cn/problems/guess-number-higher-or-lower-ii/submissions/764046333/) | 75.70% | 77.78% |
| [376. 摆动序列](376/README.md) | 中等 | 算法 | [Python 3](376/main.py) · [C++](376/solution.cpp) · [Java](376/Solution.java) | [官网通过](https://leetcode.cn/problems/wiggle-subsequence/submissions/764046398/) | 100.00% | 83.28% |
| [377. 组合总和 Ⅳ](377/README.md) | 中等 | 算法 | [Python 3](377/alternative.py) · [C++](377/solution.cpp) · [Java](377/Solution.java) | [官网通过](https://leetcode.cn/problems/combination-sum-iv/submissions/764146611/) | 97.32% | 97.15% |
| [378. 有序矩阵中第 K 小的元素](378/README.md) | 中等 | 算法 | [Python 3](378/main.py) · [C++](378/solution.cpp) · [Java](378/Solution.java) | [官网通过](https://leetcode.cn/problems/kth-smallest-element-in-a-sorted-matrix/submissions/764046517/) | 100.00% | 99.49% |
| [379. 电话目录管理系统](379/README.md) | 中等 | 算法 | [Python 3](379/solution.py) · [C++](379/solution.cpp) · [Java](379/Solution.java) | 会员 · 本地 | — | — |
| [380. O(1) 时间插入、删除和获取随机元素](380/README.md) | 中等 | 算法 | [Python 3](380/main.py) · [C++](380/solution.cpp) · [Java](380/Solution.java) | [官网通过](https://leetcode.cn/problems/insert-delete-getrandom-o1/submissions/764046574/) | 67.27% | 78.51% |
| [381. O(1) 时间插入、删除和获取随机元素 - 允许重复](381/README.md) | 困难 | 算法 | [Python 3](381/alternative.py) · [C++](381/solution.cpp) · [Java](381/Solution.java) | [官网通过](https://leetcode.cn/problems/insert-delete-getrandom-o1-duplicates-allowed/submissions/764146684/) | 26.03% | 24.66% |
| [382. 链表随机节点](382/README.md) | 中等 | 算法 | [Python 3](382/main.py) · [C++](382/solution.cpp) · [Java](382/Solution.java) | [官网通过](https://leetcode.cn/problems/linked-list-random-node/submissions/764046724/) | 98.31% | 91.57% |
| [383. 赎金信](383/README.md) | 简单 | 算法 | [Python 3](383/main.py) · [C++](383/solution.cpp) · [Java](383/Solution.java) | [官网通过](https://leetcode.cn/problems/ransom-note/submissions/764046782/) | 99.10% | 98.12% |
| [384. 打乱数组](384/README.md) | 中等 | 算法 | [Python 3](384/main.py) · [C++](384/solution.cpp) · [Java](384/Solution.java) | [官网通过](https://leetcode.cn/problems/shuffle-an-array/submissions/764046834/) | 34.58% | 32.92% |
| [385. 迷你语法分析器](385/README.md) | 中等 | 算法 | [Python 3](385/main.py) · [C++](385/solution.cpp) · [Java](385/Solution.java) | [官网通过](https://leetcode.cn/problems/mini-parser/submissions/764046896/) | 78.08% | 63.01% |
| [386. 字典序排数](386/README.md) | 中等 | 算法 | [Python 3](386/main.py) · [C++](386/solution.cpp) · [Java](386/Solution.java) | [官网通过](https://leetcode.cn/problems/lexicographical-numbers/submissions/764046976/) | 77.16% | 88.27% |
| [387. 字符串中的第一个唯一字符](387/README.md) | 简单 | 算法 | [Python 3](387/main.py) · [C++](387/solution.cpp) · [Java](387/Solution.java) | [官网通过](https://leetcode.cn/problems/first-unique-character-in-a-string/submissions/764047032/) | 80.41% | 45.75% |
| [388. 文件的最长绝对路径](388/README.md) | 中等 | 算法 | [Python 3](388/main.py) · [C++](388/solution.cpp) · [Java](388/Solution.java) | [官网通过](https://leetcode.cn/problems/longest-absolute-file-path/submissions/764047097/) | 100.00% | 31.73% |
| [389. 找不同](389/README.md) | 简单 | 算法 | [Python 3](389/main.py) · [C++](389/solution.cpp) · [Java](389/Solution.java) | [官网通过](https://leetcode.cn/problems/find-the-difference/submissions/764047156/) | 100.00% | 86.48% |
| [390. 消除游戏](390/README.md) | 中等 | 算法 | [Python 3](390/main.py) · [C++](390/solution.cpp) · [Java](390/Solution.java) | [官网通过](https://leetcode.cn/problems/elimination-game/submissions/764047214/) | 72.16% | 92.78% |
| [391. 完美矩形](391/README.md) | 困难 | 算法 | [Python 3](391/main.py) · [C++](391/solution.cpp) · [Java](391/Solution.java) | [官网通过](https://leetcode.cn/problems/perfect-rectangle/submissions/764047269/) | 76.67% | 58.89% |
| [392. 判断子序列](392/README.md) | 简单 | 算法 | [Python 3](392/main.py) · [C++](392/solution.cpp) · [Java](392/Solution.java) | [官网通过](https://leetcode.cn/problems/is-subsequence/submissions/764047331/) | 100.00% | 85.74% |
| [393. UTF-8 编码验证](393/README.md) | 中等 | 算法 | [Python 3](393/main.py) · [C++](393/solution.cpp) · [Java](393/Solution.java) | [官网通过](https://leetcode.cn/problems/utf-8-validation/submissions/764047392/) | 78.38% | 28.38% |
| [394. 字符串解码](394/README.md) | 中等 | 算法 | [Python 3](394/main.py) · [C++](394/solution.cpp) · [Java](394/Solution.java) | [官网通过](https://leetcode.cn/problems/decode-string/submissions/764029927/) | 100.00% | 32.89% |
| [395. 至少有 K 个重复字符的最长子串](395/README.md) | 中等 | 算法 | [Python 3](395/main.py) · [C++](395/solution.cpp) · [Java](395/Solution.java) | [官网通过](https://leetcode.cn/problems/longest-substring-with-at-least-k-repeating-characters/submissions/764047454/) | 100.00% | 87.76% |
| [396. 旋转函数](396/README.md) | 中等 | 算法 | [Python 3](396/main.py) · [C++](396/solution.cpp) · [Java](396/Solution.java) | [官网通过](https://leetcode.cn/problems/rotate-function/submissions/764047514/) | 99.21% | 63.78% |
| [397. 整数替换](397/README.md) | 中等 | 算法 | [Python 3](397/alternative.py) · [C++](397/solution.cpp) · [Java](397/Solution.java) | [官网通过](https://leetcode.cn/problems/integer-replacement/submissions/764159577/) | 100.00% | 54.55% |
| [398. 随机数索引](398/README.md) | 中等 | 算法 | [Python 3](398/alternative.py) · [C++](398/solution.cpp) · [Java](398/Solution.java) | [官网通过](https://leetcode.cn/problems/random-pick-index/submissions/764146739/) | 89.84% | 96.88% |
| [399. 除法求值](399/README.md) | 中等 | 算法 | [Python 3](399/main.py) · [C++](399/solution.cpp) · [Java](399/Solution.java) | [官网通过](https://leetcode.cn/problems/evaluate-division/submissions/764047692/) | 100.00% | 99.37% |
| [400. 第 N 位数字](400/README.md) | 中等 | 算法 | [Python 3](400/main.py) · [C++](400/solution.cpp) · [Java](400/Solution.java) | [官网通过](https://leetcode.cn/problems/nth-digit/submissions/764047745/) | 100.00% | 40.91% |

</div>

<a id="range-401"></a>

## 第 401–500 题

<div align="center">

| 题目 | 难度 | 类别 | 源码 | 主语言验证 | 时间击败 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [401. 二进制手表](401/README.md) | 简单 | 算法 | [Python 3](401/main.py) · [C++](401/solution.cpp) · [Java](401/Solution.java) | [官网通过](https://leetcode.cn/problems/binary-watch/submissions/764047811/) | 100.00% | 10.92% |
| [402. 移掉 K 位数字](402/README.md) | 中等 | 算法 | [Python 3](402/main.py) · [C++](402/solution.cpp) · [Java](402/Solution.java) | [官网通过](https://leetcode.cn/problems/remove-k-digits/submissions/764047874/) | 82.93% | 30.94% |
| [403. 青蛙过河](403/README.md) | 困难 | 算法 | [Python 3](403/alternative.py) · [C++](403/solution.cpp) · [Java](403/Solution.java) | [官网通过](https://leetcode.cn/problems/frog-jump/submissions/764159649/) | 100.00% | 100.00% |
| [404. 左叶子之和](404/README.md) | 简单 | 算法 | [Python 3](404/main.py) · [C++](404/solution.cpp) · [Java](404/Solution.java) | [官网通过](https://leetcode.cn/problems/sum-of-left-leaves/submissions/764047994/) | 100.00% | 79.74% |
| [405. 数字转换为十六进制数](405/README.md) | 简单 | 算法 | [Python 3](405/main.py) · [C++](405/solution.cpp) · [Java](405/Solution.java) | [官网通过](https://leetcode.cn/problems/convert-a-number-to-hexadecimal/submissions/764048057/) | 100.00% | 20.50% |
| [406. 根据身高重建队列](406/README.md) | 中等 | 算法 | [Python 3](406/alternative.py) · [C++](406/solution.cpp) · [Java](406/Solution.java) | [官网通过](https://leetcode.cn/problems/queue-reconstruction-by-height/submissions/764146799/) | 58.74% | 44.64% |
| [407. 接雨水 II](407/README.md) | 困难 | 算法 | [Python 3](407/alternative.py) · [C++](407/solution.cpp) · [Java](407/Solution.java) | [官网通过](https://leetcode.cn/problems/trapping-rain-water-ii/submissions/764159717/) | 98.71% | 7.33% |
| [408. 有效单词缩写](408/README.md) | 简单 | 算法 | [Python 3](408/solution.py) · [C++](408/solution.cpp) · [Java](408/Solution.java) | 会员 · 本地 | — | — |
| [409. 最长回文串](409/README.md) | 简单 | 算法 | [Python 3](409/alternative.py) · [C++](409/solution.cpp) · [Java](409/Solution.java) | [官网通过](https://leetcode.cn/problems/longest-palindrome/submissions/764159774/) | 62.62% | 99.14% |
| [410. 分割数组的最大值](410/README.md) | 困难 | 算法 | [Python 3](410/main.py) · [C++](410/solution.cpp) · [Java](410/Solution.java) | [官网通过](https://leetcode.cn/problems/split-array-largest-sum/submissions/764048357/) | 81.57% | 89.25% |
| [411. 最短独占单词缩写](411/README.md) | 困难 | 算法 | [Python 3](411/solution.py) · [C++](411/solution.cpp) · [Java](411/Solution.java) | 会员 · 本地 | — | — |
| [412. Fizz Buzz](412/README.md) | 简单 | 算法 | [Python 3](412/alternative.py) · [C++](412/solution.cpp) · [Java](412/Solution.java) | [官网通过](https://leetcode.cn/problems/fizz-buzz/submissions/764159839/) | 41.86% | 52.40% |
| [413. 等差数列划分](413/README.md) | 中等 | 算法 | [Python 3](413/main.py) · [C++](413/solution.cpp) · [Java](413/Solution.java) | [官网通过](https://leetcode.cn/problems/arithmetic-slices/submissions/764048474/) | 100.00% | 95.67% |
| [414. 第三大的数](414/README.md) | 简单 | 算法 | [Python 3](414/main.py) · [C++](414/solution.cpp) · [Java](414/Solution.java) | [官网通过](https://leetcode.cn/problems/third-maximum-number/submissions/764048536/) | 100.00% | 95.69% |
| [415. 字符串相加](415/README.md) | 简单 | 算法 | [Python 3](415/main.py) · [C++](415/solution.cpp) · [Java](415/Solution.java) | [官网通过](https://leetcode.cn/problems/add-strings/submissions/764048591/) | 76.81% | 65.34% |
| [416. 分割等和子集](416/README.md) | 中等 | 算法 | [Python 3](416/main.py) · [C++](416/solution.cpp) · [Java](416/Solution.java) | [官网通过](https://leetcode.cn/problems/partition-equal-subset-sum/submissions/764030786/) | 99.41% | 93.57% |
| [417. 太平洋大西洋水流问题](417/README.md) | 中等 | 算法 | [Python 3](417/main.py) · [C++](417/solution.cpp) · [Java](417/Solution.java) | [官网通过](https://leetcode.cn/problems/pacific-atlantic-water-flow/submissions/764048654/) | 90.02% | 95.51% |
| [418. 屏幕可显示句子的数量](418/README.md) | 中等 | 算法 | [Python 3](418/solution.py) · [C++](418/solution.cpp) · [Java](418/Solution.java) | 会员 · 本地 | — | — |
| [419. 棋盘上的战舰](419/README.md) | 中等 | 算法 | [Python 3](419/alternative.py) · [C++](419/solution.cpp) · [Java](419/Solution.java) | [官网通过](https://leetcode.cn/problems/battleships-in-a-board/submissions/764159910/) | 100.00% | 94.23% |
| [420. 强密码检验器](420/README.md) | 困难 | 算法 | [Python 3](420/alternative.py) · [C++](420/solution.cpp) · [Java](420/Solution.java) | [官网通过](https://leetcode.cn/problems/strong-password-checker/submissions/764159974/) | 100.00% | 86.96% |
| [421. 数组中两个数的最大异或值](421/README.md) | 中等 | 算法 | [Python 3](421/main.py) · [C++](421/solution.cpp) · [Java](421/Solution.java) | [官网通过](https://leetcode.cn/problems/maximum-xor-of-two-numbers-in-an-array/submissions/764048836/) | 85.38% | 54.97% |
| [422. 有效的单词方块](422/README.md) | 简单 | 算法 | [Python 3](422/solution.py) · [C++](422/solution.cpp) · [Java](422/Solution.java) | 会员 · 本地 | — | — |
| [423. 从英文中重建数字](423/README.md) | 中等 | 算法 | [Python 3](423/main.py) · [C++](423/solution.cpp) · [Java](423/Solution.java) | [官网通过](https://leetcode.cn/problems/reconstruct-original-digits-from-english/submissions/764048879/) | 73.81% | 33.33% |
| [424. 替换后的最长重复字符](424/README.md) | 中等 | 算法 | [Python 3](424/main.py) · [C++](424/solution.cpp) · [Java](424/Solution.java) | [官网通过](https://leetcode.cn/problems/longest-repeating-character-replacement/submissions/764048958/) | 97.26% | 98.63% |
| [425. 单词方块](425/README.md) | 困难 | 算法 | [Python 3](425/solution.py) · [C++](425/solution.cpp) · [Java](425/Solution.java) | 会员 · 本地 | — | — |
| [426. 将二叉搜索树转化为排序的双向链表](426/README.md) | 中等 | 算法 | [Python 3](426/solution.py) · [C++](426/solution.cpp) · [Java](426/Solution.java) | 会员 · 本地 | — | — |
| [427. 建立四叉树](427/README.md) | 中等 | 算法 | [Python 3](427/alternative.py) · [C++](427/solution.cpp) · [Java](427/Solution.java) | [官网通过](https://leetcode.cn/problems/construct-quad-tree/submissions/764160046/) | 45.30% | 8.72% |
| [428. 序列化和反序列化 N 叉树](428/README.md) | 困难 | 算法 | [Python 3](428/solution.py) · [C++](428/solution.cpp) · [Java](428/Solution.java) | 会员 · 本地 | — | — |
| [429. N 叉树的层序遍历](429/README.md) | 中等 | 算法 | [Python 3](429/main.py) · [C++](429/solution.cpp) · [Java](429/Solution.java) | [官网通过](https://leetcode.cn/problems/n-ary-tree-level-order-traversal/submissions/764049081/) | 82.57% | 94.53% |
| [430. 扁平化多级双向链表](430/README.md) | 中等 | 算法 | [Python 3](430/main.py) · [C++](430/solution.cpp) · [Java](430/Solution.java) | [官网通过](https://leetcode.cn/problems/flatten-a-multilevel-doubly-linked-list/submissions/764049138/) | 50.68% | 71.23% |
| [431. 将 N 叉树编码为二叉树](431/README.md) | 困难 | 算法 | [Python 3](431/solution.py) · [C++](431/solution.cpp) · [Java](431/Solution.java) | 会员 · 本地 | — | — |
| [432. 全 O(1) 的数据结构](432/README.md) | 困难 | 算法 | [Python 3](432/alternative.py) · [C++](432/solution.cpp) · [Java](432/Solution.java) | [官网通过](https://leetcode.cn/problems/all-oone-data-structure/submissions/764160183/) | 72.17% | 16.50% |
| [433. 最小基因变化](433/README.md) | 中等 | 算法 | [Python 3](433/main.py) · [C++](433/solution.cpp) · [Java](433/Solution.java) | [官网通过](https://leetcode.cn/problems/minimum-genetic-mutation/submissions/764049247/) | 100.00% | 44.12% |
| [434. 字符串中的单词数](434/README.md) | 简单 | 算法 | [Python 3](434/main.py) · [C++](434/solution.cpp) · [Java](434/Solution.java) | [官网通过](https://leetcode.cn/problems/number-of-segments-in-a-string/submissions/764049291/) | 100.00% | 67.87% |
| [435. 无重叠区间](435/README.md) | 中等 | 算法 | [Python 3](435/alternative.py) · [C++](435/solution.cpp) · [Java](435/Solution.java) | [官网通过](https://leetcode.cn/problems/non-overlapping-intervals/submissions/764146869/) | 80.58% | 25.44% |
| [436. 寻找右区间](436/README.md) | 中等 | 算法 | [Python 3](436/main.py) · [C++](436/solution.cpp) · [Java](436/Solution.java) | [官网通过](https://leetcode.cn/problems/find-right-interval/submissions/764049407/) | 94.22% | 37.34% |
| [437. 路径总和 III](437/README.md) | 中等 | 算法 | [Python 3](437/main.py) · [C++](437/solution.cpp) · [Java](437/Solution.java) | [官网通过](https://leetcode.cn/problems/path-sum-iii/submissions/764028930/) | 68.93% | 89.47% |
| [438. 找到字符串中所有字母异位词](438/README.md) | 中等 | 算法 | [Python 3](438/main.py) · [C++](438/solution.cpp) · [Java](438/Solution.java) | [官网通过](https://leetcode.cn/problems/find-all-anagrams-in-a-string/submissions/764027206/) | 94.39% | 70.99% |
| [439. 三元表达式解析器](439/README.md) | 中等 | 算法 | [Python 3](439/solution.py) · [C++](439/solution.cpp) · [Java](439/Solution.java) | 会员 · 本地 | — | — |
| [440. 字典序的第K小数字](440/README.md) | 困难 | 算法 | [Python 3](440/alternative.py) · [C++](440/solution.cpp) · [Java](440/Solution.java) | [官网通过](https://leetcode.cn/problems/k-th-smallest-in-lexicographical-order/submissions/764146945/) | 100.00% | 76.97% |
| [441. 排列硬币](441/README.md) | 简单 | 算法 | [Python 3](441/main.py) · [C++](441/solution.cpp) · [Java](441/Solution.java) | [官网通过](https://leetcode.cn/problems/arranging-coins/submissions/764049533/) | 100.00% | 11.48% |
| [442. 数组中重复的数据](442/README.md) | 中等 | 算法 | [Python 3](442/main.py) · [C++](442/solution.cpp) · [Java](442/Solution.java) | [官网通过](https://leetcode.cn/problems/find-all-duplicates-in-an-array/submissions/764049607/) | 72.73% | 18.60% |
| [443. 压缩字符串](443/README.md) | 中等 | 算法 | [Python 3](443/alternative.py) · [C++](443/solution.cpp) · [Java](443/Solution.java) | [官网通过](https://leetcode.cn/problems/string-compression/submissions/764160257/) | 58.85% | 33.41% |
| [444. 序列重建](444/README.md) | 中等 | 算法 | [Python 3](444/solution.py) · [C++](444/solution.cpp) · [Java](444/Solution.java) | 会员 · 本地 | — | — |
| [445. 两数相加 II](445/README.md) | 中等 | 算法 | [Python 3](445/alternative.py) · [C++](445/solution.cpp) · [Java](445/Solution.java) | [官网通过](https://leetcode.cn/problems/add-two-numbers-ii/submissions/764160336/) | 82.74% | 41.26% |
| [446. 等差数列划分 II - 子序列](446/README.md) | 困难 | 算法 | [Python 3](446/main.py) · [C++](446/solution.cpp) · [Java](446/Solution.java) | [官网通过](https://leetcode.cn/problems/arithmetic-slices-ii-subsequence/submissions/764049790/) | 91.94% | 85.48% |
| [447. 回旋镖的数量](447/README.md) | 中等 | 算法 | [Python 3](447/main.py) · [C++](447/solution.cpp) · [Java](447/Solution.java) | [官网通过](https://leetcode.cn/problems/number-of-boomerangs/submissions/764049847/) | 91.67% | 48.15% |
| [448. 找到所有数组中消失的数字](448/README.md) | 简单 | 算法 | [Python 3](448/alternative.py) · [C++](448/solution.cpp) · [Java](448/Solution.java) | [官网通过](https://leetcode.cn/problems/find-all-numbers-disappeared-in-an-array/submissions/764160399/) | 96.85% | 76.03% |
| [449. 序列化和反序列化二叉搜索树](449/README.md) | 中等 | 算法 | [Python 3](449/alternative.py) · [C++](449/solution.cpp) · [Java](449/Solution.java) | [官网通过](https://leetcode.cn/problems/serialize-and-deserialize-bst/submissions/764147024/) | 91.30% | 77.17% |
| [450. 删除二叉搜索树中的节点](450/README.md) | 中等 | 算法 | [Python 3](450/main.py) · [C++](450/solution.cpp) · [Java](450/Solution.java) | [官网通过](https://leetcode.cn/problems/delete-node-in-a-bst/submissions/764050024/) | 100.00% | 54.70% |
| [451. 根据字符出现频率排序](451/README.md) | 中等 | 算法 | [Python 3](451/main.py) · [C++](451/solution.cpp) · [Java](451/Solution.java) | [官网通过](https://leetcode.cn/problems/sort-characters-by-frequency/submissions/764050091/) | 90.93% | 43.91% |
| [452. 用最少数量的箭引爆气球](452/README.md) | 中等 | 算法 | [Python 3](452/alternative.py) · [C++](452/solution.cpp) · [Java](452/Solution.java) | [官网通过](https://leetcode.cn/problems/minimum-number-of-arrows-to-burst-balloons/submissions/764160466/) | 93.78% | 60.70% |
| [453. 最小操作次数使数组元素相等](453/README.md) | 中等 | 算法 | [Python 3](453/main.py) · [C++](453/solution.cpp) · [Java](453/Solution.java) | [官网通过](https://leetcode.cn/problems/minimum-moves-to-equal-array-elements/submissions/764050224/) | 48.35% | 16.10% |
| [454. 四数相加 II](454/README.md) | 中等 | 算法 | [Python 3](454/main.py) · [C++](454/solution.cpp) · [Java](454/Solution.java) | [官网通过](https://leetcode.cn/problems/4sum-ii/submissions/764050286/) | 97.64% | 90.05% |
| [455. 分发饼干](455/README.md) | 简单 | 算法 | [Python 3](455/main.py) · [C++](455/solution.cpp) · [Java](455/Solution.java) | [官网通过](https://leetcode.cn/problems/assign-cookies/submissions/764050350/) | 92.43% | 71.07% |
| [456. 132 模式](456/README.md) | 中等 | 算法 | [Python 3](456/main.py) · [C++](456/solution.cpp) · [Java](456/Solution.java) | [官网通过](https://leetcode.cn/problems/132-pattern/submissions/764050402/) | 96.88% | 21.13% |
| [457. 环形数组是否存在循环](457/README.md) | 中等 | 算法 | [Python 3](457/main.py) · [C++](457/solution.cpp) · [Java](457/Solution.java) | [官网通过](https://leetcode.cn/problems/circular-array-loop/submissions/764050457/) | 100.00% | 85.19% |
| [458. 可怜的小猪](458/README.md) | 困难 | 算法 | [Python 3](458/main.py) · [C++](458/solution.cpp) · [Java](458/Solution.java) | [官网通过](https://leetcode.cn/problems/poor-pigs/submissions/764050529/) | 100.00% | 76.84% |
| [459. 重复的子字符串](459/README.md) | 简单 | 算法 | [Python 3](459/main.py) · [C++](459/solution.cpp) · [Java](459/Solution.java) | [官网通过](https://leetcode.cn/problems/repeated-substring-pattern/submissions/764050591/) | 72.95% | 87.16% |
| [460. LFU 缓存](460/README.md) | 困难 | 算法 | [Python 3](460/alternative.py) · [C++](460/solution.cpp) · [Java](460/Solution.java) | [官网通过](https://leetcode.cn/problems/lfu-cache/submissions/764147094/) | 87.00% | 40.46% |
| [461. 汉明距离](461/README.md) | 简单 | 算法 | [Python 3](461/main.py) · [C++](461/solution.cpp) · [Java](461/Solution.java) | [官网通过](https://leetcode.cn/problems/hamming-distance/submissions/764050714/) | 100.00% | 51.07% |
| [462. 最小操作次数使数组元素相等 II](462/README.md) | 中等 | 算法 | [Python 3](462/main.py) · [C++](462/solution.cpp) · [Java](462/Solution.java) | [官网通过](https://leetcode.cn/problems/minimum-moves-to-equal-array-elements-ii/submissions/764050789/) | 87.17% | 81.72% |
| [463. 岛屿的周长](463/README.md) | 简单 | 算法 | [Python 3](463/main.py) · [C++](463/solution.cpp) · [Java](463/Solution.java) | [官网通过](https://leetcode.cn/problems/island-perimeter/submissions/764050844/) | 92.26% | 84.51% |
| [464. 我能赢吗](464/README.md) | 中等 | 算法 | [Python 3](464/alternative.py) · [C++](464/solution.cpp) · [Java](464/Solution.java) | [官网通过](https://leetcode.cn/problems/can-i-win/submissions/764147172/) | 99.64% | 99.64% |
| [465. 最优账单平衡](465/README.md) | 困难 | 算法 | [Python 3](465/solution.py) · [C++](465/solution.cpp) · [Java](465/Solution.java) | 会员 · 本地 | — | — |
| [466. 统计重复个数](466/README.md) | 困难 | 算法 | [Python 3](466/main.py) · [C++](466/solution.cpp) · [Java](466/Solution.java) | [官网通过](https://leetcode.cn/problems/count-the-repetitions/submissions/764050979/) | 72.73% | 22.73% |
| [467. 环绕字符串中唯一的子字符串](467/README.md) | 中等 | 算法 | [Python 3](467/main.py) · [C++](467/solution.cpp) · [Java](467/Solution.java) | [官网通过](https://leetcode.cn/problems/unique-substrings-in-wraparound-string/submissions/764051050/) | 100.00% | 17.09% |
| [468. 验证IP地址](468/README.md) | 中等 | 算法 | [Python 3](468/main.py) · [C++](468/solution.cpp) · [Java](468/Solution.java) | [官网通过](https://leetcode.cn/problems/validate-ip-address/submissions/764051114/) | 100.00% | 92.48% |
| [469. 凸多边形](469/README.md) | 中等 | 算法 | [Python 3](469/solution.py) · [C++](469/solution.cpp) · [Java](469/Solution.java) | 会员 · 本地 | — | — |
| [470. 用 Rand7() 实现 Rand10()](470/README.md) | 中等 | 算法 | [Python 3](470/main.py) · [C++](470/solution.cpp) · [Java](470/Solution.java) | [官网通过](https://leetcode.cn/problems/implement-rand10-using-rand7/submissions/764051165/) | 82.41% | 81.93% |
| [471. 编码最短长度的字符串](471/README.md) | 困难 | 算法 | [Python 3](471/solution.py) · [C++](471/solution.cpp) · [Java](471/Solution.java) | 会员 · 本地 | — | — |
| [472. 连接词](472/README.md) | 困难 | 算法 | [Python 3](472/main.py) · [C++](472/solution.cpp) · [Java](472/Solution.java) | [官网通过](https://leetcode.cn/problems/concatenated-words/submissions/764051219/) | 97.14% | 88.57% |
| [473. 火柴拼正方形](473/README.md) | 中等 | 算法 | [Python 3](473/main.py) · [C++](473/solution.cpp) · [Java](473/Solution.java) | [官网通过](https://leetcode.cn/problems/matchsticks-to-square/submissions/764051277/) | 98.45% | 13.47% |
| [474. 一和零](474/README.md) | 中等 | 算法 | [Python 3](474/main.py) · [C++](474/solution.cpp) · [Java](474/Solution.java) | [官网通过](https://leetcode.cn/problems/ones-and-zeroes/submissions/764051340/) | 99.85% | 63.13% |
| [475. 供暖器](475/README.md) | 中等 | 算法 | [Python 3](475/main.py) · [C++](475/solution.cpp) · [Java](475/Solution.java) | [官网通过](https://leetcode.cn/problems/heaters/submissions/764051413/) | 76.73% | 75.64% |
| [476. 数字的补数](476/README.md) | 简单 | 算法 | [Python 3](476/alternative.py) · [C++](476/solution.cpp) · [Java](476/Solution.java) | [官网通过](https://leetcode.cn/problems/number-complement/submissions/764147228/) | 100.00% | 43.38% |
| [477. 汉明距离总和](477/README.md) | 中等 | 算法 | [Python 3](477/main.py) · [C++](477/solution.cpp) · [Java](477/Solution.java) | [官网通过](https://leetcode.cn/problems/total-hamming-distance/submissions/764051522/) | 73.98% | 82.93% |
| [478. 在圆内随机生成点](478/README.md) | 中等 | 算法 | [Python 3](478/main.py) · [C++](478/solution.cpp) · [Java](478/Solution.java) | [官网通过](https://leetcode.cn/problems/generate-random-point-in-a-circle/submissions/764051581/) | 85.71% | 25.27% |
| [479. 最大回文数乘积](479/README.md) | 困难 | 算法 | [Python 3](479/main.py) · [C++](479/solution.cpp) · [Java](479/Solution.java) | [官网通过](https://leetcode.cn/problems/largest-palindrome-product/submissions/764051646/) | 88.37% | 30.23% |
| [480. 滑动窗口中位数](480/README.md) | 困难 | 算法 | [Python 3](480/main.py) · [C++](480/solution.cpp) · [Java](480/Solution.java) | [官网通过](https://leetcode.cn/problems/sliding-window-median/submissions/764051716/) | 45.55% | 33.33% |
| [481. 神奇字符串](481/README.md) | 中等 | 算法 | [Python 3](481/main.py) · [C++](481/solution.cpp) · [Java](481/Solution.java) | [官网通过](https://leetcode.cn/problems/magical-string/submissions/764051774/) | 100.00% | 84.18% |
| [482. 密钥格式化](482/README.md) | 简单 | 算法 | [Python 3](482/main.py) · [C++](482/solution.cpp) · [Java](482/Solution.java) | [官网通过](https://leetcode.cn/problems/license-key-formatting/submissions/764051837/) | 92.31% | 89.97% |
| [483. 最小好进制](483/README.md) | 困难 | 算法 | [Python 3](483/main.py) · [C++](483/solution.cpp) · [Java](483/Solution.java) | [官网通过](https://leetcode.cn/problems/smallest-good-base/submissions/764051894/) | 97.73% | 55.68% |
| [484. 寻找排列](484/README.md) | 中等 | 算法 | [Python 3](484/solution.py) · [C++](484/solution.cpp) · [Java](484/Solution.java) | 会员 · 本地 | — | — |
| [485. 最大连续 1 的个数](485/README.md) | 简单 | 算法 | [Python 3](485/main.py) · [C++](485/solution.cpp) · [Java](485/Solution.java) | [官网通过](https://leetcode.cn/problems/max-consecutive-ones/submissions/764051944/) | 87.23% | 58.42% |
| [486. 预测赢家](486/README.md) | 中等 | 算法 | [Python 3](486/main.py) · [C++](486/solution.cpp) · [Java](486/Solution.java) | [官网通过](https://leetcode.cn/problems/predict-the-winner/submissions/764051995/) | 100.00% | 89.97% |
| [487. 最大连续1的个数 II](487/README.md) | 中等 | 算法 | [Python 3](487/solution.py) · [C++](487/solution.cpp) · [Java](487/Solution.java) | 会员 · 本地 | — | — |
| [488. 祖玛游戏](488/README.md) | 困难 | 算法 | [Python 3](488/alternative.py) · [C++](488/solution.cpp) · [Java](488/Solution.java) | [官网通过](https://leetcode.cn/problems/zuma-game/submissions/764160533/) | 43.00% | 23.00% |
| [489. 扫地机器人](489/README.md) | 困难 | 算法 | [Python 3](489/solution.py) · [C++](489/solution.cpp) · [Java](489/Solution.java) | 会员 · 本地 | — | — |
| [490. 迷宫](490/README.md) | 中等 | 算法 | [Python 3](490/solution.py) · [C++](490/solution.cpp) · [Java](490/Solution.java) | 会员 · 本地 | — | — |
| [491. 非递减子序列](491/README.md) | 中等 | 算法 | [Python 3](491/main.py) · [C++](491/solution.cpp) · [Java](491/Solution.java) | [官网通过](https://leetcode.cn/problems/non-decreasing-subsequences/submissions/764052111/) | 69.73% | 9.18% |
| [492. 构造矩形](492/README.md) | 简单 | 算法 | [Python 3](492/main.py) · [C++](492/solution.cpp) · [Java](492/Solution.java) | [官网通过](https://leetcode.cn/problems/construct-the-rectangle/submissions/764052159/) | 100.00% | 88.41% |
| [493. 翻转对](493/README.md) | 困难 | 算法 | [Python 3](493/main.py) · [C++](493/solution.cpp) · [Java](493/Solution.java) | [官网通过](https://leetcode.cn/problems/reverse-pairs/submissions/764052208/) | 99.31% | 49.83% |
| [494. 目标和](494/README.md) | 中等 | 算法 | [Python 3](494/main.py) · [C++](494/solution.cpp) · [Java](494/Solution.java) | [官网通过](https://leetcode.cn/problems/target-sum/submissions/764052267/) | 96.18% | 99.85% |
| [495. 提莫攻击](495/README.md) | 简单 | 算法 | [Python 3](495/alternative.py) · [C++](495/solution.cpp) · [Java](495/Solution.java) | [官网通过](https://leetcode.cn/problems/teemo-attacking/submissions/764160657/) | 89.43% | 99.59% |
| [496. 下一个更大元素 I](496/README.md) | 简单 | 算法 | [Python 3](496/main.py) · [C++](496/solution.cpp) · [Java](496/Solution.java) | [官网通过](https://leetcode.cn/problems/next-greater-element-i/submissions/764052398/) | 100.00% | 83.18% |
| [497. 非重叠矩形中的随机点](497/README.md) | 中等 | 算法 | [Python 3](497/main.py) · [C++](497/solution.cpp) · [Java](497/Solution.java) | [官网通过](https://leetcode.cn/problems/random-point-in-non-overlapping-rectangles/submissions/764052453/) | 89.09% | 81.82% |
| [498. 对角线遍历](498/README.md) | 中等 | 算法 | [Python 3](498/main.py) · [C++](498/solution.cpp) · [Java](498/Solution.java) | [官网通过](https://leetcode.cn/problems/diagonal-traverse/submissions/764052514/) | 64.36% | 86.19% |
| [499. 迷宫 III](499/README.md) | 困难 | 算法 | [Python 3](499/solution.py) · [C++](499/solution.cpp) · [Java](499/Solution.java) | 会员 · 本地 | — | — |
| [500. 键盘行](500/README.md) | 简单 | 算法 | [Python 3](500/main.py) · [C++](500/solution.cpp) · [Java](500/Solution.java) | [官网通过](https://leetcode.cn/problems/keyboard-row/submissions/764052562/) | 100.00% | 98.10% |

</div>

<a id="range-501"></a>

## 第 501–600 题

<div align="center">

| 题目 | 难度 | 类别 | 源码 | 主语言验证 | 时间击败 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [501. 二叉搜索树中的众数](501/README.md) | 简单 | 算法 | [Python 3](501/alternative.py) · [C++](501/solution.cpp) · [Java](501/Solution.java) | [官网通过](https://leetcode.cn/problems/find-mode-in-binary-search-tree/submissions/764147391/) | 76.56% | 72.44% |
| [502. IPO](502/README.md) | 困难 | 算法 | [Python 3](502/main.py) · [C++](502/solution.cpp) · [Java](502/Solution.java) | [官网通过](https://leetcode.cn/problems/ipo/submissions/764052681/) | 91.49% | 92.11% |
| [503. 下一个更大元素 II](503/README.md) | 中等 | 算法 | [Python 3](503/main.py) · [C++](503/solution.cpp) · [Java](503/Solution.java) | [官网通过](https://leetcode.cn/problems/next-greater-element-ii/submissions/764052750/) | 95.57% | 68.58% |
| [504. 七进制数](504/README.md) | 简单 | 算法 | [Python 3](504/main.py) · [C++](504/solution.cpp) · [Java](504/Solution.java) | [官网通过](https://leetcode.cn/problems/base-7/submissions/764052800/) | 100.00% | 96.36% |
| [505. 迷宫 II](505/README.md) | 中等 | 算法 | [Python 3](505/solution.py) · [C++](505/solution.cpp) · [Java](505/Solution.java) | 会员 · 本地 | — | — |
| [506. 相对名次](506/README.md) | 简单 | 算法 | [Python 3](506/main.py) · [C++](506/solution.cpp) · [Java](506/Solution.java) | [官网通过](https://leetcode.cn/problems/relative-ranks/submissions/764052872/) | 85.94% | 95.98% |
| [507. 完美数](507/README.md) | 简单 | 算法 | [Python 3](507/main.py) · [C++](507/solution.cpp) · [Java](507/Solution.java) | [官网通过](https://leetcode.cn/problems/perfect-number/submissions/764052946/) | 88.45% | 42.23% |
| [508. 出现次数最多的子树元素和](508/README.md) | 中等 | 算法 | [Python 3](508/alternative.py) · [C++](508/solution.cpp) · [Java](508/Solution.java) | [官网通过](https://leetcode.cn/problems/most-frequent-subtree-sum/submissions/764147475/) | 37.21% | 5.32% |
| [509. 斐波那契数](509/README.md) | 简单 | 算法 | [Python 3](509/main.py) · [C++](509/solution.cpp) · [Java](509/Solution.java) | [官网通过](https://leetcode.cn/problems/fibonacci-number/submissions/764053058/) | 56.24% | 99.93% |
| [510. 二叉搜索树中的中序后继 II](510/README.md) | 中等 | 算法 | [Python 3](510/solution.py) · [C++](510/solution.cpp) · [Java](510/Solution.java) | 会员 · 本地 | — | — |
| [511. 游戏玩法分析 I](511/README.md) | 简单 | 数据库 | [PostgreSQL](511/solution.sql) · [Pandas](511/pandas_answer.py) | [官网通过](https://leetcode.cn/problems/game-play-analysis-i/submissions/764164101/) | 81.36% | 100.00% |
| [512. 游戏玩法分析 II](512/README.md) | 简单 | 数据库 | [PostgreSQL](512/solution.sql) · [Pandas](512/pandas_answer.py) | 会员 · 本地 | — | — |
| [513. 找树左下角的值](513/README.md) | 中等 | 算法 | [Python 3](513/main.py) · [C++](513/solution.cpp) · [Java](513/Solution.java) | [官网通过](https://leetcode.cn/problems/find-bottom-left-tree-value/submissions/764053120/) | 61.43% | 92.31% |
| [514. 自由之路](514/README.md) | 困难 | 算法 | [Python 3](514/main.py) · [C++](514/solution.cpp) · [Java](514/Solution.java) | [官网通过](https://leetcode.cn/problems/freedom-trail/submissions/764053178/) | 96.00% | 100.00% |
| [515. 在每个树行中找最大值](515/README.md) | 中等 | 算法 | [Python 3](515/alternative.py) · [C++](515/solution.cpp) · [Java](515/Solution.java) | [官网通过](https://leetcode.cn/problems/find-largest-value-in-each-tree-row/submissions/764160943/) | 100.00% | 23.73% |
| [516. 最长回文子序列](516/README.md) | 中等 | 算法 | [Python 3](516/main.py) · [C++](516/solution.cpp) · [Java](516/Solution.java) | [官网通过](https://leetcode.cn/problems/longest-palindromic-subsequence/submissions/764053287/) | 99.95% | 95.31% |
| [517. 超级洗衣机](517/README.md) | 困难 | 算法 | [Python 3](517/main.py) · [C++](517/solution.cpp) · [Java](517/Solution.java) | [官网通过](https://leetcode.cn/problems/super-washing-machines/submissions/764053347/) | 82.35% | 61.76% |
| [518. 零钱兑换 II](518/README.md) | 中等 | 算法 | [Python 3](518/alternative.py) · [C++](518/solution.cpp) · [Java](518/Solution.java) | [官网通过](https://leetcode.cn/problems/coin-change-ii/submissions/764161012/) | 100.00% | 97.67% |
| [519. 随机翻转矩阵](519/README.md) | 中等 | 算法 | [Python 3](519/alternative.py) · [C++](519/solution.cpp) · [Java](519/Solution.java) | [官网通过](https://leetcode.cn/problems/random-flip-matrix/submissions/764161086/) | 85.71% | 76.19% |
| [520. 检测大写字母](520/README.md) | 简单 | 算法 | [Python 3](520/main.py) · [C++](520/solution.cpp) · [Java](520/Solution.java) | [官网通过](https://leetcode.cn/problems/detect-capital/submissions/764053498/) | 100.00% | 12.15% |
| [521. 最长特殊序列 Ⅰ](521/README.md) | 简单 | 算法 | [Python 3](521/main.py) · [C++](521/solution.cpp) · [Java](521/Solution.java) | [官网通过](https://leetcode.cn/problems/longest-uncommon-subsequence-i/submissions/764053548/) | 100.00% | 97.62% |
| [522. 最长特殊序列 II](522/README.md) | 中等 | 算法 | [Python 3](522/main.py) · [C++](522/solution.cpp) · [Java](522/Solution.java) | [官网通过](https://leetcode.cn/problems/longest-uncommon-subsequence-ii/submissions/764053585/) | 100.00% | 97.87% |
| [523. 连续的子数组和](523/README.md) | 中等 | 算法 | [Python 3](523/alternative.py) · [C++](523/solution.cpp) · [Java](523/Solution.java) | [官网通过](https://leetcode.cn/problems/continuous-subarray-sum/submissions/764161153/) | 99.63% | 95.02% |
| [524. 通过删除字母匹配到字典里最长单词](524/README.md) | 中等 | 算法 | [Python 3](524/main.py) · [C++](524/solution.cpp) · [Java](524/Solution.java) | [官网通过](https://leetcode.cn/problems/longest-word-in-dictionary-through-deleting/submissions/764053708/) | 94.64% | 5.95% |
| [525. 连续数组](525/README.md) | 中等 | 算法 | [Python 3](525/main.py) · [C++](525/solution.cpp) · [Java](525/Solution.java) | [官网通过](https://leetcode.cn/problems/contiguous-array/submissions/764053772/) | 99.65% | 59.08% |
| [526. 优美的排列](526/README.md) | 中等 | 算法 | [Python 3](526/main.py) · [C++](526/solution.cpp) · [Java](526/Solution.java) | [官网通过](https://leetcode.cn/problems/beautiful-arrangement/submissions/764053819/) | 100.00% | 34.83% |
| [527. 单词缩写](527/README.md) | 困难 | 算法 | [Python 3](527/solution.py) · [C++](527/solution.cpp) · [Java](527/Solution.java) | 会员 · 本地 | — | — |
| [528. 按权重随机选择](528/README.md) | 中等 | 算法 | [Python 3](528/main.py) · [C++](528/solution.cpp) · [Java](528/Solution.java) | [官网通过](https://leetcode.cn/problems/random-pick-with-weight/submissions/764053868/) | 73.04% | 28.53% |
| [529. 扫雷游戏](529/README.md) | 中等 | 算法 | [Python 3](529/main.py) · [C++](529/solution.cpp) · [Java](529/Solution.java) | [官网通过](https://leetcode.cn/problems/minesweeper/submissions/764053926/) | 100.00% | 79.65% |
| [530. 二叉搜索树的最小绝对差](530/README.md) | 简单 | 算法 | [Python 3](530/main.py) · [C++](530/solution.cpp) · [Java](530/Solution.java) | [官网通过](https://leetcode.cn/problems/minimum-absolute-difference-in-bst/submissions/764053983/) | 74.86% | 83.24% |
| [531. 孤独像素 I](531/README.md) | 中等 | 算法 | [Python 3](531/solution.py) · [C++](531/solution.cpp) · [Java](531/Solution.java) | 会员 · 本地 | — | — |
| [532. 数组中的 k-diff 数对](532/README.md) | 中等 | 算法 | [Python 3](532/main.py) · [C++](532/solution.cpp) · [Java](532/Solution.java) | [官网通过](https://leetcode.cn/problems/k-diff-pairs-in-an-array/submissions/764054047/) | 90.38% | 34.62% |
| [533. 孤独像素 II](533/README.md) | 中等 | 算法 | [Python 3](533/solution.py) · [C++](533/solution.cpp) · [Java](533/Solution.java) | 会员 · 本地 | — | — |
| [534. 游戏玩法分析 III](534/README.md) | 中等 | 数据库 | [PostgreSQL](534/solution.sql) · [Pandas](534/pandas_answer.py) | 会员 · 本地 | — | — |
| [535. TinyURL 的加密与解密](535/README.md) | 中等 | 算法 | [Python 3](535/alternative.py) · [C++](535/solution.cpp) · [Java](535/Solution.java) | [官网通过](https://leetcode.cn/problems/encode-and-decode-tinyurl/submissions/764161230/) | 74.00% | 20.00% |
| [536. 从字符串生成二叉树](536/README.md) | 中等 | 算法 | [Python 3](536/solution.py) · [C++](536/solution.cpp) · [Java](536/Solution.java) | 会员 · 本地 | — | — |
| [537. 复数乘法](537/README.md) | 中等 | 算法 | [Python 3](537/alternative.py) · [C++](537/solution.cpp) · [Java](537/Solution.java) | [官网通过](https://leetcode.cn/problems/complex-number-multiplication/submissions/764147544/) | 100.00% | 9.84% |
| [538. 把二叉搜索树转换为累加树](538/README.md) | 中等 | 算法 | [Python 3](538/alternative.py) · [C++](538/solution.cpp) · [Java](538/Solution.java) | [官网通过](https://leetcode.cn/problems/convert-bst-to-greater-tree/submissions/764147594/) | 64.20% | 85.03% |
| [539. 最小时间差](539/README.md) | 中等 | 算法 | [Python 3](539/main.py) · [C++](539/solution.cpp) · [Java](539/Solution.java) | [官网通过](https://leetcode.cn/problems/minimum-time-difference/submissions/764054262/) | 100.00% | 98.78% |
| [540. 有序数组中的单一元素](540/README.md) | 中等 | 算法 | [Python 3](540/main.py) · [C++](540/solution.cpp) · [Java](540/Solution.java) | [官网通过](https://leetcode.cn/problems/single-element-in-a-sorted-array/submissions/764054314/) | 100.00% | 67.92% |
| [541. 反转字符串 II](541/README.md) | 简单 | 算法 | [Python 3](541/main.py) · [C++](541/solution.cpp) · [Java](541/Solution.java) | [官网通过](https://leetcode.cn/problems/reverse-string-ii/submissions/764054358/) | 100.00% | 96.24% |
| [542. 01 矩阵](542/README.md) | 中等 | 算法 | [Python 3](542/alternative.py) · [C++](542/solution.cpp) · [Java](542/Solution.java) | [官网通过](https://leetcode.cn/problems/01-matrix/submissions/764161298/) | 100.00% | 91.44% |
| [543. 二叉树的直径](543/README.md) | 简单 | 算法 | [Python 3](543/alternative.py) · [C++](543/solution.cpp) · [Java](543/Solution.java) | [官网通过](https://leetcode.cn/problems/diameter-of-binary-tree/submissions/764032726/) | 87.61% | 99.98% |
| [544. 输出比赛匹配对](544/README.md) | 中等 | 算法 | [Python 3](544/solution.py) · [C++](544/solution.cpp) · [Java](544/Solution.java) | 会员 · 本地 | — | — |
| [545. 二叉树的边界](545/README.md) | 中等 | 算法 | [Python 3](545/solution.py) · [C++](545/solution.cpp) · [Java](545/Solution.java) | 会员 · 本地 | — | — |
| [546. 移除盒子](546/README.md) | 困难 | 算法 | [Python 3](546/main.py) · [C++](546/solution.cpp) · [Java](546/Solution.java) | [官网通过](https://leetcode.cn/problems/remove-boxes/submissions/764054463/) | 94.00% | 56.00% |
| [547. 省份数量](547/README.md) | 中等 | 算法 | [Python 3](547/main.py) · [C++](547/solution.cpp) · [Java](547/Solution.java) | [官网通过](https://leetcode.cn/problems/number-of-provinces/submissions/764054534/) | 76.73% | 71.08% |
| [548. 将数组分割成和相等的子数组](548/README.md) | 困难 | 算法 | [Python 3](548/solution.py) · [C++](548/solution.cpp) · [Java](548/Solution.java) | 会员 · 本地 | — | — |
| [549. 二叉树最长连续序列 II](549/README.md) | 中等 | 算法 | [Python 3](549/solution.py) · [C++](549/solution.cpp) · [Java](549/Solution.java) | 会员 · 本地 | — | — |
| [550. 游戏玩法分析 IV](550/README.md) | 中等 | 数据库 | [PostgreSQL](550/solution.sql) · [Pandas](550/pandas_answer.py) | [官网通过](https://leetcode.cn/problems/game-play-analysis-iv/submissions/764164271/) | 43.65% | 100.00% |
| [551. 学生出勤记录 I](551/README.md) | 简单 | 算法 | [Python 3](551/main.py) · [C++](551/solution.cpp) · [Java](551/Solution.java) | [官网通过](https://leetcode.cn/problems/student-attendance-record-i/submissions/764054593/) | 100.00% | 37.50% |
| [552. 学生出勤记录 II](552/README.md) | 困难 | 算法 | [Python 3](552/main.py) · [C++](552/solution.cpp) · [Java](552/Solution.java) | [官网通过](https://leetcode.cn/problems/student-attendance-record-ii/submissions/764054638/) | 95.65% | 82.61% |
| [553. 最优除法](553/README.md) | 中等 | 算法 | [Python 3](553/main.py) · [C++](553/solution.cpp) · [Java](553/Solution.java) | [官网通过](https://leetcode.cn/problems/optimal-division/submissions/764054686/) | 100.00% | 79.17% |
| [554. 砖墙](554/README.md) | 中等 | 算法 | [Python 3](554/alternative.py) · [C++](554/solution.cpp) · [Java](554/Solution.java) | [官网通过](https://leetcode.cn/problems/brick-wall/submissions/764161361/) | 62.95% | 14.76% |
| [555. 分割连接字符串](555/README.md) | 中等 | 算法 | [Python 3](555/solution.py) · [C++](555/solution.cpp) · [Java](555/Solution.java) | 会员 · 本地 | — | — |
| [556. 下一个更大元素 III](556/README.md) | 中等 | 算法 | [Python 3](556/main.py) · [C++](556/solution.cpp) · [Java](556/Solution.java) | [官网通过](https://leetcode.cn/problems/next-greater-element-iii/submissions/764054802/) | 100.00% | 80.00% |
| [557. 反转字符串中的单词 III](557/README.md) | 简单 | 算法 | [Python 3](557/alternative.py) · [C++](557/solution.cpp) · [Java](557/Solution.java) | [官网通过](https://leetcode.cn/problems/reverse-words-in-a-string-iii/submissions/764161427/) | 100.00% | 95.81% |
| [558. 四叉树交集](558/README.md) | 中等 | 算法 | [Python 3](558/alternative.py) · [C++](558/solution.cpp) · [Java](558/Solution.java) | [官网通过](https://leetcode.cn/problems/logical-or-of-two-binary-grids-represented-as-quad-trees/submissions/764161496/) | 55.36% | 91.07% |
| [559. N 叉树的最大深度](559/README.md) | 简单 | 算法 | [Python 3](559/alternative.py) · [C++](559/solution.cpp) · [Java](559/Solution.java) | [官网通过](https://leetcode.cn/problems/maximum-depth-of-n-ary-tree/submissions/764161565/) | 70.82% | 95.23% |
| [560. 和为 K 的子数组](560/README.md) | 中等 | 算法 | [Python 3](560/main.py) · [C++](560/solution.cpp) · [Java](560/Solution.java) | [官网通过](https://leetcode.cn/problems/subarray-sum-equals-k/submissions/764027253/) | 97.00% | 72.42% |
| [561. 数组拆分](561/README.md) | 简单 | 算法 | [Python 3](561/main.py) · [C++](561/solution.cpp) · [Java](561/Solution.java) | [官网通过](https://leetcode.cn/problems/array-partition/submissions/764147869/) | 76.09% | 80.16% |
| [562. 矩阵中最长的连续1线段](562/README.md) | 中等 | 算法 | [Python 3](562/solution.py) · [C++](562/solution.cpp) · [Java](562/Solution.java) | 会员 · 本地 | — | — |
| [563. 二叉树的坡度](563/README.md) | 简单 | 算法 | [Python 3](563/alternative.py) · [C++](563/solution.cpp) · [Java](563/Solution.java) | [官网通过](https://leetcode.cn/problems/binary-tree-tilt/submissions/764161642/) | 24.86% | 39.19% |
| [564. 寻找最近的回文数](564/README.md) | 困难 | 算法 | [Python 3](564/main.py) · [C++](564/solution.cpp) · [Java](564/Solution.java) | [官网通过](https://leetcode.cn/problems/find-the-closest-palindrome/submissions/764148021/) | 100.00% | 91.67% |
| [565. 数组嵌套](565/README.md) | 中等 | 算法 | [Python 3](565/alternative.py) · [C++](565/solution.cpp) · [Java](565/Solution.java) | [官网通过](https://leetcode.cn/problems/array-nesting/submissions/764161709/) | 100.00% | 46.67% |
| [566. 重塑矩阵](566/README.md) | 简单 | 算法 | [Python 3](566/alternative.py) · [C++](566/solution.cpp) · [Java](566/Solution.java) | [官网通过](https://leetcode.cn/problems/reshape-the-matrix/submissions/764161766/) | 100.00% | 98.34% |
| [567. 字符串的排列](567/README.md) | 中等 | 算法 | [Python 3](567/main.py) · [C++](567/solution.cpp) · [Java](567/Solution.java) | [官网通过](https://leetcode.cn/problems/permutation-in-string/submissions/764148217/) | 92.50% | 99.62% |
| [568. 最大休假天数](568/README.md) | 困难 | 算法 | [Python 3](568/solution.py) · [C++](568/solution.cpp) · [Java](568/Solution.java) | 会员 · 本地 | — | — |
| [569. 员工薪水中位数](569/README.md) | 困难 | 数据库 | [PostgreSQL](569/solution.sql) · [Pandas](569/pandas_answer.py) | 会员 · 本地 | — | — |
| [570. 至少有5名直接下属的经理](570/README.md) | 中等 | 数据库 | [PostgreSQL](570/solution.sql) · [Pandas](570/pandas_answer.py) | [官网通过](https://leetcode.cn/problems/managers-with-at-least-5-direct-reports/submissions/764164417/) | 16.30% | 100.00% |
| [571. 给定数字的频率查询中位数](571/README.md) | 困难 | 数据库 | [PostgreSQL](571/solution.sql) · [Pandas](571/pandas_answer.py) | 会员 · 本地 | — | — |
| [572. 另一棵树的子树](572/README.md) | 简单 | 算法 | [Python 3](572/main.py) · [C++](572/solution.cpp) · [Java](572/Solution.java) | [官网通过](https://leetcode.cn/problems/subtree-of-another-tree/submissions/764148298/) | 97.82% | 58.08% |
| [573. 松鼠模拟](573/README.md) | 中等 | 算法 | [Python 3](573/solution.py) · [C++](573/solution.cpp) · [Java](573/Solution.java) | 会员 · 本地 | — | — |
| [574. 当选者](574/README.md) | 中等 | 数据库 | [PostgreSQL](574/solution.sql) · [Pandas](574/pandas_answer.py) | 会员 · 本地 | — | — |
| [575. 分糖果](575/README.md) | 简单 | 算法 | [Python 3](575/main.py) · [C++](575/solution.cpp) · [Java](575/Solution.java) | [官网通过](https://leetcode.cn/problems/distribute-candies/submissions/764148368/) | 45.35% | 58.14% |
| [576. 出界的路径数](576/README.md) | 中等 | 算法 | [Python 3](576/main.py) · [C++](576/solution.cpp) · [Java](576/Solution.java) | [官网通过](https://leetcode.cn/problems/out-of-boundary-paths/submissions/764148441/) | 91.67% | 32.29% |
| [577. 员工奖金](577/README.md) | 简单 | 数据库 | [PostgreSQL](577/solution.sql) · [Pandas](577/pandas_answer.py) | [官网通过](https://leetcode.cn/problems/employee-bonus/submissions/764164554/) | 21.43% | 100.00% |
| [578. 查询回答率最高的问题](578/README.md) | 中等 | 数据库 | [PostgreSQL](578/solution.sql) · [Pandas](578/pandas_answer.py) | 会员 · 本地 | — | — |
| [579. 查询员工的累计薪水](579/README.md) | 困难 | 数据库 | [PostgreSQL](579/solution.sql) · [Pandas](579/pandas_answer.py) | 会员 · 本地 | — | — |
| [580. 统计各专业学生人数](580/README.md) | 中等 | 数据库 | [PostgreSQL](580/solution.sql) · [Pandas](580/pandas_answer.py) | 会员 · 本地 | — | — |
| [581. 最短无序连续子数组](581/README.md) | 中等 | 算法 | [Python 3](581/main.py) · [C++](581/solution.cpp) · [Java](581/Solution.java) | [官网通过](https://leetcode.cn/problems/shortest-unsorted-continuous-subarray/submissions/764148501/) | 75.24% | 98.46% |
| [582. 杀掉进程](582/README.md) | 中等 | 算法 | [Python 3](582/solution.py) · [C++](582/solution.cpp) · [Java](582/Solution.java) | 会员 · 本地 | — | — |
| [583. 两个字符串的删除操作](583/README.md) | 中等 | 算法 | [Python 3](583/main.py) · [C++](583/solution.cpp) · [Java](583/Solution.java) | [官网通过](https://leetcode.cn/problems/delete-operation-for-two-strings/submissions/764148573/) | 100.00% | 91.47% |
| [584. 寻找用户推荐人](584/README.md) | 简单 | 数据库 | [PostgreSQL](584/solution.sql) · [Pandas](584/pandas_answer.py) | [官网通过](https://leetcode.cn/problems/find-customer-referee/submissions/764164673/) | 53.55% | 100.00% |
| [585. 2016年的投资](585/README.md) | 中等 | 数据库 | [PostgreSQL](585/solution.sql) · [Pandas](585/pandas_answer.py) | [官网通过](https://leetcode.cn/problems/investments-in-2016/submissions/764164846/) | 8.06% | 100.00% |
| [586. 订单最多的客户](586/README.md) | 简单 | 数据库 | [PostgreSQL](586/solution.sql) · [Pandas](586/pandas_answer.py) | [官网通过](https://leetcode.cn/problems/customer-placing-the-largest-number-of-orders/submissions/764164982/) | 13.79% | 100.00% |
| [587. 安装栅栏](587/README.md) | 困难 | 算法 | [Python 3](587/main.py) · [C++](587/solution.cpp) · [Java](587/Solution.java) | [官网通过](https://leetcode.cn/problems/erect-the-fence/submissions/764148629/) | 92.11% | 94.74% |
| [588. 设计内存文件系统](588/README.md) | 困难 | 算法 | [Python 3](588/solution.py) · [C++](588/solution.cpp) · [Java](588/Solution.java) | 会员 · 本地 | — | — |
| [589. N 叉树的前序遍历](589/README.md) | 简单 | 算法 | [Python 3](589/main.py) · [C++](589/solution.cpp) · [Java](589/Solution.java) | [官网通过](https://leetcode.cn/problems/n-ary-tree-preorder-traversal/submissions/764148702/) | 69.68% | 16.49% |
| [590. N 叉树的后序遍历](590/README.md) | 简单 | 算法 | [Python 3](590/main.py) · [C++](590/solution.cpp) · [Java](590/Solution.java) | [官网通过](https://leetcode.cn/problems/n-ary-tree-postorder-traversal/submissions/764148760/) | 73.05% | 99.03% |
| [591. 标签验证器](591/README.md) | 困难 | 算法 | [Python 3](591/alternative.py) · [C++](591/solution.cpp) · [Java](591/Solution.java) | [官网通过](https://leetcode.cn/problems/tag-validator/submissions/764161918/) | 30.00% | 56.67% |
| [592. 分数加减运算](592/README.md) | 中等 | 算法 | [Python 3](592/alternative.py) · [C++](592/solution.cpp) · [Java](592/Solution.java) | [官网通过](https://leetcode.cn/problems/fraction-addition-and-subtraction/submissions/764161978/) | 100.00% | 85.00% |
| [593. 有效的正方形](593/README.md) | 中等 | 算法 | [Python 3](593/main.py) · [C++](593/solution.cpp) · [Java](593/Solution.java) | [官网通过](https://leetcode.cn/problems/valid-square/submissions/764148951/) | 100.00% | 25.88% |
| [594. 最长和谐子序列](594/README.md) | 简单 | 算法 | [Python 3](594/main.py) · [C++](594/solution.cpp) · [Java](594/Solution.java) | [官网通过](https://leetcode.cn/problems/longest-harmonious-subsequence/submissions/764149015/) | 92.48% | 10.28% |
| [595. 大的国家](595/README.md) | 简单 | 数据库 | [PostgreSQL](595/solution.sql) · [Pandas](595/pandas_answer.py) | [官网通过](https://leetcode.cn/problems/big-countries/submissions/764165108/) | 68.10% | 100.00% |
| [596. 至少 5 名学生的课](596/README.md) | 简单 | 数据库 | [PostgreSQL](596/solution.sql) · [Pandas](596/pandas_answer.py) | [官网通过](https://leetcode.cn/problems/classes-with-at-least-5-students/submissions/764165242/) | 5.56% | 100.00% |
| [597. 好友申请 I：总体通过率](597/README.md) | 简单 | 数据库 | [PostgreSQL](597/solution.sql) · [Pandas](597/pandas_answer.py) | 会员 · 本地 | — | — |
| [598. 区间加法 II](598/README.md) | 简单 | 算法 | [Python 3](598/main.py) · [C++](598/solution.cpp) · [Java](598/Solution.java) | [官网通过](https://leetcode.cn/problems/range-addition-ii/submissions/764149084/) | 100.00% | 53.10% |
| [599. 两个列表的最小索引总和](599/README.md) | 简单 | 算法 | [Python 3](599/main.py) · [C++](599/solution.cpp) · [Java](599/Solution.java) | [官网通过](https://leetcode.cn/problems/minimum-index-sum-of-two-lists/submissions/764149152/) | 90.46% | 84.65% |
| [600. 不含连续1的非负整数](600/README.md) | 困难 | 算法 | [Python 3](600/main.py) · [C++](600/solution.cpp) · [Java](600/Solution.java) | [官网通过](https://leetcode.cn/problems/non-negative-integers-without-consecutive-ones/submissions/764149214/) | 100.00% | 80.43% |

</div>
